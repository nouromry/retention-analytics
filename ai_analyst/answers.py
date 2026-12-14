"""Answers that cost no tokens: the precomputed example answers and a cache of live answers.

The free Groq tier gives the whole hosted app about 50 questions a day, so:

- The 6 example questions on the page are answered from `eval/recorded_examples.json`, written
  by the evaluation run (`python -m ai_analyst.eval`): the model's answer, its SQL and the result,
  each one checked against the reference query. They are served with no model call at all, and
  `verify()` re-runs their SQL on the current data (the Dagster asset `ai_catalog` does it after
  every export) so a stale answer is noticed.
- Every other answer is cached for a day, across sessions, by its normalised text and the
  questions just before it (the model sees them as context); an answer given with no context
  also serves the same question later in any context. So the same question costs tokens once.
  Only answers and the model's refusals are cached, never a failure (quota, network) or a
  clarifying question.
"""
from __future__ import annotations

import json
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from ai_analyst import config

PRECOMPUTED_PATH = config.PACKAGE_DIR / "eval" / "recorded_examples.json"
# The buttons on the page, in this order; the evaluation records an answer for each one.
EXAMPLE_QUESTIONS = [
    "What is our repeat purchase rate?",
    "Show monthly revenue from January to June 2018.",
    "How many customers are in each RFM segment?",
    "According to the causal estimate, how much does a late first delivery change the review "
    "score?",
    "Which state has the highest 180-day repeat rate?",
    "Which growth lever would add the most revenue at a plausible size?",
]
CACHE_TTL_S = 24 * 3600
CACHE_MAX_ENTRIES = 500


def normalize(question: str) -> str:
    """Lower case, one space between words, no punctuation at the end, plain quotes."""
    q = unicodedata.normalize("NFKC", question or "").lower()
    q = q.replace("’", "'").replace("‘", "'").replace("“", '"').replace(
        "”", '"')
    q = " ".join(q.split())
    return re.sub(r"[\s?.!]+$", "", q)


def cache_key(question: str, previous: list[str] | None = None) -> str:
    """The question, plus the last questions the model would see as context."""
    context = [normalize(p) for p in (previous or [])[-3:]]
    return " || ".join([*context, normalize(question)])


def lookup_keys(question: str, previous: list[str] | None = None) -> list[str]:
    """Where to look: the question in its context, then the question alone. An answer is
    stored under the question alone only when it was given with no context, so a follow-up
    ("and in 2017?") is never served to someone whose context differs."""
    keys = [cache_key(question, previous), cache_key(question)]
    return list(dict.fromkeys(keys))


def load_precomputed(path: Path = PRECOMPUTED_PATH) -> dict[str, dict]:
    """Normalised question -> a page turn (answered, with its table)."""
    if not path.exists():
        return {}
    out = {}
    for r in json.loads(path.read_text(encoding="utf-8")):
        out[normalize(r["question"])] = {
            "question": r["question"], "status": "answer", "text": r["text"], "sql": r["sql"],
            "df": pd.DataFrame(r["result"]) if r.get("result") else None,
            "chart": r.get("chart"), "caveats": r.get("caveats") or [], "source": "precomputed",
        }
    return out


def verify(run: Callable[[str], pd.DataFrame], path: Path = PRECOMPUTED_PATH) -> list[str]:
    """Questions whose recorded result no longer matches what their SQL returns today."""
    from ai_analyst.eval.scoring import match

    stale = []
    for turn in load_precomputed(path).values():
        try:
            ok, _ = match(turn["df"], run(turn["sql"]))
        except Exception:  # the SQL no longer runs on the current tables
            ok = False
        if not ok:
            stale.append(turn["question"])
    return stale


class AnswerCache:
    """A small thread-safe dict with a time-to-live, shared by all sessions of one server."""

    def __init__(self, ttl_s: float = CACHE_TTL_S, max_entries: int = CACHE_MAX_ENTRIES,
                 clock: Callable[[], float] = time.monotonic):
        self.ttl_s, self.max_entries, self._clock = ttl_s, max_entries, clock
        self._items: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            stored, turn = item
            if self._clock() - stored > self.ttl_s:
                del self._items[key]
                return None
            self._items.move_to_end(key)
            return turn

    def put(self, key: str, turn: dict) -> None:
        with self._lock:
            self._items[key] = (self._clock(), turn)
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)


def cacheable(answer) -> bool:
    """An answer or a refusal from the model goes in the cache; a failure or a clarifying
    question (it depends on what the person meant) does not."""
    if answer.service_error:
        return False
    return (answer.status == "answer" and answer.sql is not None) or answer.status == "refused"
