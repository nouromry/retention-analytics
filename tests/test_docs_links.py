"""Every relative link and image in the README and the docs points to something that exists.

Checks Markdown links and images, HTML <img src>, and #anchors (against GitHub's heading ids).
Web links are not fetched: CI stays offline.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from pipelines.config import PROJECT_ROOT

DOCS = sorted([PROJECT_ROOT / "README.md", PROJECT_ROOT / "CHANGELOG.md",
               PROJECT_ROOT / "app" / "data" / "README.md",
               *(PROJECT_ROOT / "docs").glob("*.md")])
_LINK = re.compile(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_IMG = re.compile(r"<img[^>]+src=\"([^\"]+)\"")
_FENCE = re.compile(r"^(```|~~~).*?^\1", re.S | re.M)
_INLINE_CODE = re.compile(r"`[^`\n]*`")


def _slug(heading: str) -> str:
    """GitHub's id for a heading."""
    text = re.sub(r"[`*_~]|\[([^\]]*)\]\([^)]*\)", r"\1", heading.strip()).lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def anchors(path: Path) -> set[str]:
    text = _FENCE.sub("", path.read_text(encoding="utf-8"))
    seen: dict[str, int] = {}
    out = set()
    for h in re.findall(r"^#{1,6}\s+(.+?)\s*#*\s*$", text, re.M):
        s = _slug(h)
        n = seen.get(s, 0)
        out.add(s if n == 0 else f"{s}-{n}")
        seen[s] = n + 1
    return out


def links(path: Path) -> list[str]:
    text = _FENCE.sub("", path.read_text(encoding="utf-8"))
    text = _INLINE_CODE.sub("", text)
    return _LINK.findall(text) + _IMG.findall(text)


def broken(path: Path) -> list[str]:
    bad = []
    for target in links(path):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I):    # http:, https:, mailto: ...
            continue
        file_part, _, anchor = target.partition("#")
        dest = (path.parent / file_part).resolve() if file_part else path
        if not dest.exists():
            bad.append(f"{target}: no such file")
        elif anchor and dest.suffix == ".md" and anchor not in anchors(dest):
            bad.append(f"{target}: no heading with that id")
    return bad


def test_the_docs_are_found():
    names = {p.name for p in DOCS}
    assert {"README.md", "CHANGELOG.md", "phases.md", "ai_analyst_card.md"} <= names


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(PROJECT_ROOT)))
def test_no_broken_relative_links(doc):
    assert broken(doc) == []


def test_the_checker_notices_broken_links(tmp_path):
    (tmp_path / "there.md").write_text("# A heading\n", encoding="utf-8")
    doc = tmp_path / "doc.md"
    doc.write_text("# Title\n[ok](there.md#a-heading) [gone](missing.md) ![img](img/x.png)\n"
                   "[bad anchor](there.md#nope) [self](#title) [web](https://example.com)\n"
                   "```\n[in code](ignored.md)\n```\n", encoding="utf-8")
    assert broken(doc) == ["missing.md: no such file", "img/x.png: no such file",
                           "there.md#nope: no heading with that id"]
