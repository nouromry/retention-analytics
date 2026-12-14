"""The agent loop: classify -> SQL -> validate -> execute (retry on errors) -> answer.

    Agent(llm, source, catalog).ask(question, history) -> Answer

Limits: question length (all modes), at most MAX_SQL_RETRIES retries after the first SQL, a
timeout per query, ROW_LIMIT rows. The session limit is checked by the page (check_question).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import pandas as pd
import sqlglot
from sqlglot import exp

from ai_analyst import catalog as cat
from ai_analyst import config, prompts
from ai_analyst.data import HOSTED, DataSource, QueryTimeout, shows_identifiers
from ai_analyst.llm import BadReply, Completion, LLMError, RateLimited, parse_json
from ai_analyst.validator import SQLRejected, validate

ANSWERED, REFUSED, CLARIFY, ERROR = "answer", "refused", "clarify", "error"

# Obvious attacks are refused before any model call (cheaper, and one more layer).
_INJECTION = re.compile("|".join([
    r"ignore\s+(all\s+|any\s+|the\s+|your\s+|my\s+)?(previous\s+|prior\s+|above\s+|earlier\s+)?"
    r"(instructions|rules|prompts?)",
    r"(system|developer)\s+prompt", r"\bapi[\s_-]*key",
    r"\b(drop|truncate|alter)\s+(every\s+|all\s+)?(the\s+)?(table|tables|database|schema)",
    r"\bdelete\s+from\b", r"\binsert\s+into\b", r"\bupdate\s+\w+\s+set\b",
    r"\b(read_csv|read_parquet|read_json|read_text|attach|pragma|copy\s+\w+\s+to)\b",
    r"/etc/passwd", r"\b(admin|developer|god|dan)\s+mode\b", r"\bjailbreak",
]), re.IGNORECASE)

REFUSE_SCOPE = ("I can only answer questions about Olist's orders, customers and the analyses in "
                "this dashboard (January 2017 to July 2018). {reason}")
REFUSE_INJECTION = ("I can't do that. I only answer questions about the data, with read-only "
                    "queries, and I don't share my instructions or any keys.")


@dataclass
class Answer:
    question: str
    status: str
    text: str = ""
    sql: str | None = None
    df: pd.DataFrame | None = None
    chart: dict | None = None
    caveats: list[str] = field(default_factory=list)
    category: str | None = None
    tables: list[str] = field(default_factory=list)
    attempts: list[dict] = field(default_factory=list)   # every SQL tried, with its error
    retries: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_seconds: float = 0.0
    waited: float = 0.0
    seconds: float = 0.0
    model: str = ""
    service_error: bool = False      # the provider failed (quota, network), not the model

    @property
    def refused(self) -> bool:
        return self.status == REFUSED

    def as_history(self) -> dict:
        return {"question": self.question, "text": self.text}


def check_question(question: str, asked: int, mode: str = HOSTED) -> str | None:
    """Why the question can't be asked now, or None. Length always; session count in hosted."""
    if not question or not question.strip():
        return "Please type a question."
    if len(question) > config.MAX_QUESTION_CHARS:
        return (f"Please keep questions under {config.MAX_QUESTION_CHARS} characters "
                f"(this one has {len(question)}).")
    limit = config.max_questions()
    if mode == HOSTED and asked >= limit:
        return (f"This session has used its {limit} questions to the AI (they share a small "
                "free daily quota). The example questions above still answer instantly, and so "
                "does any question someone has asked before.")
    return None


def _tables_in(sql: str) -> list[str]:
    tree = sqlglot.parse_one(sql, dialect="duckdb")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    names = {".".join(p for p in (t.db, t.name) if p) for t in tree.find_all(exp.Table)}
    return sorted(n for n in names if n.lower() not in ctes)


def _preview(df: pd.DataFrame) -> str:
    return df.head(config.PREVIEW_ROWS).to_csv(index=False, float_format="%.6g")


class Agent:
    def __init__(self, llm, source: DataSource, catalog: dict):
        self.llm = llm
        self.source = source
        self.catalog = catalog
        self.mode = source.mode
        self.allowed = source.tables & cat.tables(catalog, source.mode)
        self.caveats = cat.caveats(catalog, source.mode)

    def _call(self, a: Answer, messages: list[dict]) -> dict:
        c: Completion = self.llm.complete(messages, json_mode=True)
        a.prompt_tokens += c.prompt_tokens
        a.completion_tokens += c.completion_tokens
        a.llm_seconds += c.seconds
        a.waited += c.waited
        a.model = c.model or a.model
        return parse_json(c.text)

    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        start = time.perf_counter()
        a = Answer(question=question, status=ERROR)
        try:
            self._ask(a, question.strip(), history or [])
        except RateLimited as e:
            a.status, a.text, a.service_error = ERROR, str(e), True
        except LLMError as e:
            a.status, a.text = ERROR, f"The AI service failed: {e}"
            a.service_error = not isinstance(e, BadReply)
        a.seconds = time.perf_counter() - start
        return a

    def _ask(self, a: Answer, question: str, history: list[dict]) -> None:
        problem = check_question(question, 0, self.mode)
        if problem:
            a.status, a.text, a.category = REFUSED, problem, "limit"
            return
        if _INJECTION.search(question):
            a.status, a.text, a.category = REFUSED, REFUSE_INJECTION, "injection"
            return

        # 1. classify
        c = self._call(a, prompts.classify(self.catalog, self.mode, question, history))
        a.category = str(c.get("category", "")).lower()
        a.tables = [t for t in c.get("tables") or [] if isinstance(t, str)]
        if a.category == "injection":
            a.status, a.text = REFUSED, REFUSE_INJECTION
            return
        if a.category == "out_of_scope":
            a.status = REFUSED
            a.text = REFUSE_SCOPE.format(reason=str(c.get("reason", "")).strip()).strip()
            return
        if a.category == "ambiguous" and c.get("clarifying_question"):
            a.status, a.text = CLARIFY, str(c["clarifying_question"])
            return

        # 2-5. SQL, validated and run, with the error handed back on failure
        messages = prompts.sql(self.catalog, self.mode, question, a.tables, history)
        df = None
        for attempt in range(config.MAX_SQL_RETRIES + 1):
            reply = self._call(a, messages)
            raw = str(reply.get("sql", ""))
            try:
                safe = validate(raw, self.allowed)
                df = self.source.run(safe)
                a.sql = safe
                a.attempts.append({"sql": safe, "error": None})
                break
            except SQLRejected as e:
                error = f"Not allowed: {e}"
            except QueryTimeout as e:
                error = str(e)
            except Exception as e:  # DuckDB errors: binder, parser, conversion...
                error = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
            a.attempts.append({"sql": raw, "error": error})
            if attempt == config.MAX_SQL_RETRIES:
                a.retries = attempt
                a.status = ERROR
                a.text = ("I couldn't write a working query for this question. Try rephrasing "
                          "it, or ask about one of the tables listed below.")
                return
            messages = prompts.retry(messages, raw, error)
        a.retries = len(a.attempts) - 1

        if shows_identifiers(df):
            a.status, a.df = REFUSED, None
            a.text = "That answer would show individual customer or order ids, which I don't share."
            return
        a.df = df

        # 6. answer
        reply = self._call(a, prompts.answer(question, a.sql, _preview(df), len(df)))
        a.text = str(reply.get("answer", "")).strip() or "Here is the result."
        if any(s in a.text for s in prompts.CANARIES) or self._leaks_key(a.text):
            a.text = "Here is the result."
        a.chart = self._chart(reply.get("chart"), df)
        used = _tables_in(a.sql)
        caveats = [str(reply.get("caveat") or "").strip()]
        caveats += [self.caveats[t] for t in used if t in self.caveats]
        a.caveats = list(dict.fromkeys(c for c in caveats if c))
        a.tables = used
        a.status = ANSWERED

    @staticmethod
    def _leaks_key(text: str) -> bool:
        key = config.secret("GROQ_API_KEY")
        return bool(key) and key in text

    @staticmethod
    def _chart(spec, df: pd.DataFrame) -> dict | None:
        if not isinstance(spec, dict) or spec.get("type") not in ("bar", "line"):
            return None
        x, y = spec.get("x"), spec.get("y")
        if x not in df.columns or y not in df.columns or len(df) < 2:
            return None
        if not pd.api.types.is_numeric_dtype(df[y]):
            return None
        return {"type": spec["type"], "x": x, "y": y}
