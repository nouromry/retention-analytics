"""Does a generated result match the reference result? Compared on values, not on SQL text.

- Every column of the reference must be found in the prediction (by its values, whatever its
  name); extra columns in the prediction are fine.
- Same rows, in any order. Numbers within 0.5% (relative). A rate stored 0-1 also matches when
  given in percent (x100). Dates compare as YYYY-MM-DD and 'YYYY-MM' as its first day; text
  ignores case and surrounding spaces.
- When the reference is one row ("which month ...?") and the prediction has several, its first
  row must match: a sorted list with the right answer on top answers the question.
"""
from __future__ import annotations

import itertools
import math
import re
from datetime import date, datetime

import pandas as pd

TOLERANCE = 0.005


def _norm(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NaT:
        return None
    if isinstance(v, pd.Timestamp | datetime):
        return v.date().isoformat()
    if isinstance(v, date):
        return v.isoformat()
    if hasattr(v, "item") and not isinstance(v, str):  # numpy scalars
        v = v.item()
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, int | float):
        return float(v)
    s = str(v).strip().lower()
    if re.fullmatch(r"\d{4}-\d{2}", s):
        return f"{s}-01"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}[ t]00:00:00", s):
        return s[:10]
    return s


def _close(a, b, scale: float = 1.0) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, float) and isinstance(b, float):
        b = b / scale
        return abs(a - b) <= max(TOLERANCE * max(abs(a), abs(b)), 1e-9)
    return a == b


def _column(df: pd.DataFrame, c) -> list:
    return [_norm(v) for v in df[c].tolist()]


def _key(v):
    return (0, v, "") if isinstance(v, float) else (1, 0.0, "" if v is None else str(v))


def _rows_match(ref_cols: list[list], pred_cols: list[list], scales: list[float]) -> bool:
    ref_rows = sorted(zip(*ref_cols, strict=True), key=lambda r: [_key(v) for v in r])
    pred_rows = sorted(zip(*[[v / s if isinstance(v, float) else v for v in col]
                             for col, s in zip(pred_cols, scales, strict=True)], strict=True),
                       key=lambda r: [_key(v) for v in r])
    return all(_close(a, b) for ra, rb in zip(ref_rows, pred_rows, strict=True)
               for a, b in zip(ra, rb, strict=True))


def match(ref: pd.DataFrame, pred: pd.DataFrame | None) -> tuple[bool, str]:
    if pred is None:
        return False, "no result"
    if len(ref) == 1 and len(pred) > 1:
        pred = pred.head(1)
    if len(pred) != len(ref):
        return False, f"{len(pred)} rows instead of {len(ref)}"
    if len(ref) == 0:
        return True, "both empty"
    ref_cols = [_column(ref, c) for c in ref.columns]
    pred_cols = [_column(pred, c) for c in pred.columns]

    # candidate prediction columns (and scale) for each reference column, by sorted values
    candidates = []
    for rc in ref_cols:
        rs = sorted(rc, key=_key)
        found = []
        for j, pc in enumerate(pred_cols):
            for scale in (1.0, 100.0):
                if scale != 1.0 and not all(isinstance(v, float) for v in pc if v is not None):
                    continue
                ps = sorted([v / scale if isinstance(v, float) else v for v in pc], key=_key)
                if all(_close(a, b) for a, b in zip(rs, ps, strict=True)):
                    found.append((j, scale))
                    break
        if not found:
            return False, f"no column matches the reference values {rs[:3]}"
        candidates.append(found)

    for combo in itertools.product(*candidates):
        cols = [j for j, _ in combo]
        if len(set(cols)) != len(cols):
            continue
        if _rows_match(ref_cols, [pred_cols[j] for j in cols], [s for _, s in combo]):
            return True, "match"
    return False, "the right values, but not on the same rows"
