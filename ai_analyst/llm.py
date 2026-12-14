"""LLM providers behind one small interface: complete(messages) -> Completion.

- GroqLLM: the default; OpenAI-compatible HTTP API. Key from GROQ_API_KEY (env or Streamlit
  secrets), model from GROQ_MODEL. Short rate-limit waits (HTTP 429, tokens per minute) are
  waited out and kept apart from the latency; a long one (the daily quota) fails at once with a
  plain message, unless the caller is patient (the evaluation). Error messages from Groq are
  cleaned: no key, no organisation id, no links.
- OllamaLLM: a local model (http://localhost:11434).
- FakeLLM: scripted answers for the tests; no network.

Plain urllib, so the dashboard needs no extra package.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field

from ai_analyst import config

USER_AGENT = "retention-analytics-ai-analyst/1.0"


class LLMError(Exception):
    """The provider failed. The message never holds the API key."""


class BadReply(LLMError):
    """The model answered, but not with the JSON object we asked for (the model's fault)."""


class RateLimited(LLMError):
    """The provider's quota is used up for longer than we are willing to wait."""


class NoAPIKey(LLMError):
    pass


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    seconds: float = 0.0       # time spent waiting for the model, rate-limit waits excluded
    waited: float = 0.0        # time spent waiting out rate limits


def parse_json(text: str) -> dict:
    """The first JSON object in the text (models sometimes wrap it in a code fence)."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise BadReply("The model did not return JSON.") from None
        try:
            value = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise BadReply("The model returned invalid JSON.") from e
    if not isinstance(value, dict):
        raise BadReply("The model did not return a JSON object.")
    return value


def _post(url: str, body: dict, headers: dict, timeout: float) -> tuple[dict, dict]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": USER_AGENT, **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode()), dict(r.headers)


class GroqLLM:
    name = "groq"

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 timeout: float = 60, max_rate_limit_waits: int = 8, max_wait_s: float = 30):
        self._key = api_key or config.secret("GROQ_API_KEY")
        if not self._key:
            raise NoAPIKey("GROQ_API_KEY is not set.")
        self.model = model or config.groq_model()
        self.timeout = timeout
        self.max_waits = max_rate_limit_waits
        self.max_wait_s = max_wait_s          # longer waits fail fast (the eval raises it)

    def patient(self, max_wait_s: float = 1800, max_waits: int = 60) -> GroqLLM:
        """Wait out even the daily quota (for the evaluation, not the dashboard)."""
        self.max_wait_s, self.max_waits = max_wait_s, max_waits
        return self

    def __repr__(self) -> str:  # never show the key
        return f"GroqLLM(model={self.model!r})"

    def complete(self, messages: list[dict], json_mode: bool = True) -> Completion:
        body = {"model": self.model, "messages": messages, "temperature": 0,
                "max_completion_tokens": 2048}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
        waited, start = 0.0, time.perf_counter()
        for attempt in range(self.max_waits + 1):
            try:
                data, _ = _post(config.GROQ_URL, body,
                                {"Authorization": f"Bearer {self._key}"}, self.timeout)
                break
            except urllib.error.HTTPError as e:
                raw = e.read().decode(errors="replace")
                detail = clean_error(raw, self._key)
                if e.code == 429:
                    pause = _retry_after(e.headers, attempt)
                    if pause > self.max_wait_s or attempt >= self.max_waits:
                        raise RateLimited(_quota_message(pause)) from None
                    time.sleep(pause)
                    waited += pause
                    continue
                if e.code == 400 and "json_validate_failed" in raw and json_mode:
                    body.pop("response_format", None)   # let it answer, parse_json copes
                    json_mode = False
                    continue
                raise LLMError(f"Groq returned HTTP {e.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                if self.max_wait_s >= 600 and attempt < self.max_waits:   # patient: ride it out
                    time.sleep(30)
                    continue
                raise LLMError(f"Groq could not be reached: {getattr(e, 'reason', e)}") from None
        else:
            raise RateLimited(_quota_message(0))
        usage = data.get("usage", {})
        return Completion(text=data["choices"][0]["message"].get("content") or "",
                          prompt_tokens=usage.get("prompt_tokens", 0),
                          completion_tokens=usage.get("completion_tokens", 0),
                          model=data.get("model", self.model),
                          seconds=time.perf_counter() - start - waited, waited=waited)


def _retry_after(headers, attempt: int) -> float:
    try:
        return float(headers.get("retry-after")) + 0.5
    except (TypeError, ValueError, AttributeError):
        return min(2.0 * 2 ** attempt, 60.0)


def _quota_message(pause: float) -> str:
    when = f" in about {max(1, round(pause / 60))} min" if pause else " in a few minutes"
    return f"The AI service's free quota is used up for now; please try again{when}."


def clean_error(raw: str, key: str | None = None) -> str:
    """Groq's error message without the key, the organisation id or links, at most 200 chars."""
    try:
        msg = json.loads(raw)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        msg = raw
    if key:
        msg = msg.replace(key, "***")
    msg = re.sub(r"in organization `[^`]*`", "", msg)
    msg = re.sub(r"\borg_[A-Za-z0-9]+", "org_***", msg)
    msg = re.sub(r"https?://\S+", "", msg)
    msg = re.sub(r"gsk_[A-Za-z0-9]+", "gsk_***", msg)
    return " ".join(msg.split())[:200]


class OllamaLLM:
    name = "ollama"

    def __init__(self, model: str | None = None, url: str = config.OLLAMA_URL,
                 timeout: float = 300):
        self.model = model or config.ollama_model()
        self.url = url
        self.timeout = timeout

    def complete(self, messages: list[dict], json_mode: bool = True) -> Completion:
        body = {"model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": 0}}
        if json_mode:
            body["format"] = "json"
        start = time.perf_counter()
        try:
            data, _ = _post(self.url, body, {}, self.timeout)
        except (urllib.error.URLError, TimeoutError) as e:
            raise LLMError(f"Ollama could not be reached: {getattr(e, 'reason', e)}") from None
        return Completion(text=data["message"]["content"],
                          prompt_tokens=data.get("prompt_eval_count", 0),
                          completion_tokens=data.get("eval_count", 0), model=self.model,
                          seconds=time.perf_counter() - start)


@dataclass
class FakeLLM:
    """Answers from a script: a list of replies (str or dict), or a function of the messages.

    `FakeLLM()` with no script plays a small, sensible analyst (used by the page test): it
    reads the step from the system prompt and answers with the monthly revenue in the window.
    """
    script: list | Callable[[list[dict]], str | dict] | None = None
    name: str = "fake"
    model: str = "fake"
    calls: list[list[dict]] = field(default_factory=list)

    def complete(self, messages: list[dict], json_mode: bool = True) -> Completion:
        self.calls.append(messages)
        if callable(self.script):
            reply = self.script(messages)
        elif self.script is not None:
            if not self.script:
                raise LLMError("FakeLLM: the script is used up.")
            reply = self.script.pop(0)
        else:
            reply = _default_reply(messages)
        text = json.dumps(reply) if isinstance(reply, dict) else str(reply)
        return Completion(text=text, prompt_tokens=sum(len(m["content"]) for m in messages) // 4,
                          completion_tokens=len(text) // 4, model=self.model, seconds=0.0)


def _default_reply(messages: list[dict]) -> dict:
    system = messages[0]["content"]
    if "STEP: classify" in system:
        return {"category": "answerable", "tables": ["monthly_metrics"], "reason": "monthly data"}
    if "STEP: sql" in system:
        return {"sql": "SELECT year_month, revenue FROM monthly_metrics "
                       "WHERE is_in_analysis_window ORDER BY year_month"}
    return {"answer": "Revenue grew through 2017 and held at about R$ 1M a month in 2018.",
            "chart": {"type": "line", "x": "year_month", "y": "revenue"},
            "caveat": "Only the months of the analysis window."}


def get_llm(provider: str | None = None):
    """The configured provider. NoAPIKey when Groq is chosen without a key."""
    provider = (provider or config.provider()).lower()
    if provider == "groq":
        return GroqLLM()
    if provider == "ollama":
        return OllamaLLM()
    if provider == "fake":
        return FakeLLM()
    raise LLMError(f"Unknown provider {provider!r}: use groq, ollama or fake.")
