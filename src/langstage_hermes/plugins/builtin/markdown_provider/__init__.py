"""``MarkdownProvider`` — bundled, zero-dependency ``MemoryProvider``.

Recalls relevant sections from ``<HERMES_HOME>/memories/notes/*.md`` via
plain keyword overlap. Designed for the case where the user has
hand-authored or agent-written context that's too long for the
frozen-snapshot ``MEMORY.md`` (which is 2200 chars) but worth surfacing
when relevant — e.g. project briefs, architectural notes, personal cheat
sheets.

Why markdown + a Python function instead of a service:

- ``MEMORY.md`` and ``USER.md`` are already in the system prompt every
  turn (the frozen-snapshot layer). They don't *need* a recall provider.
- The interesting surface is "long-form context the agent should pull in
  only when relevant" — and for that, plain markdown files + substring
  search are sufficient. No external service, no auth, no embeddings.
- The agent can write its own notes here via the filesystem tools when
  it discovers something worth remembering at length.

Notes file format
-----------------

Each ``.md`` file is split into sections at every H1 / H2 / H3 heading
(``#``, ``##``, ``###``); text before the first heading is its own section.
Each section starts with its **ancestor headings**, then its own heading and
body, so a nested ``### Rolling back`` under ``# Payments`` / ``## Operations``
comes back as ``# Payments`` / ``## Operations`` / ``### Rolling back`` / body
and the recall result carries its own context (gh #121). A ``#`` line inside a
fenced code block is a comment, not a heading (gh #282). ``recall(query)``
returns sections whose lowered text contains any query token of length ≥ 3.

This is deliberately dumb — keyword overlap is robust, debuggable, and
fast. Anyone wanting BM25 / vector / dialectic recall can write their
own provider against the :class:`MemoryProvider` ABC and ship it as a
plugin.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import ClassVar, Literal

from langstage_hermes.memory.provider import (
    MemoryProvider,
    RecallMode,
    available_providers,
    register_provider,
)

logger = logging.getLogger(__name__)


def _resolve_notes_dir() -> Path:
    """``<HERMES_HOME>/memories/notes`` — matches the rest of the memory layout."""
    from langstage_hermes.config import hermes_home

    home = str(hermes_home())
    return Path(home) / "memories" / "notes"


_SECTION_HEAD = re.compile(r"^(#{1,3})[ \t]+(.+)$", re.MULTILINE)
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$", re.MULTILINE)


def _fenced_spans(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of each fenced code block; one never closed runs to the end."""
    spans: list[tuple[int, int]] = []
    fence, start = "", 0
    for m in _FENCE.finditer(text):
        marks, rest = m.group(1), m.group(2)
        if not fence:
            if not (marks[0] == "`" and "`" in rest):  # ```inline``` isn't a fence
                fence, start = marks, m.start()
        elif marks[0] == fence[0] and len(marks) >= len(fence) and not rest.strip():
            spans.append((start, m.end()))
            fence = ""
    if fence:
        spans.append((start, len(text)))
    return spans


def _split_into_sections(text: str) -> list[str]:
    """Split a markdown file at H1 / H2 / H3 boundaries.

    Each section keeps its own heading and is prefixed with the headings of its
    ancestors (the enclosing ``#`` / ``##``), so a recalled ``###`` chunk says
    which project/service it belongs to instead of arriving context-less (gh #121).
    A heading with nothing under it but deeper headings is not a section of its own:
    they already carry it (gh #283).
    """
    if not text.strip():
        return []
    fenced = _fenced_spans(text)
    matches = [m for m in _SECTION_HEAD.finditer(text) if not any(start <= m.start() < end for start, end in fenced)]
    if not matches:
        # No headings — the whole file is one section.
        return [text.strip()]
    sections: list[str] = []
    # Anything before the first heading is its own preamble section.
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(preamble)
    # Heading stack: (level, heading line) for the current ancestor path.
    stack: list[tuple[int, str]] = []
    for i, m in enumerate(matches):
        level = len(m.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        ancestors = [line for _lvl, line in stack]
        stack.append((level, m.group(0).strip()))
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunk = text[start:end].strip()
        carried = i + 1 < len(matches) and len(matches[i + 1].group(1)) > level
        if chunk and not (carried and chunk == m.group(0).strip()):
            sections.append("\n".join([*ancestors, chunk]))
    return sections


def _tokenize_query(query: str) -> list[str]:
    """Lowercased query tokens of length ≥ 3 — short tokens ('a', 'in', 'is')
    create too much noise. Punctuation is stripped."""
    raw = re.findall(r"[a-zA-Z0-9_]+", query.lower())
    return [t for t in raw if len(t) >= 3]


def search_notes(query: str, notes_dir: Path, *, limit: int = 5) -> list[str]:
    """Pure recall function — exported for direct use without instantiating
    the provider (so the agent's tooling, tests, or CLI can call it too).

    Ranks sections by the count of distinct query tokens present, then puts those
    with text under their heading first, then the shorter ones (more focused snippets).
    """
    return _ranked_sections(query, notes_dir)[:limit]


def skipped_notes_note(notes_dir: Path) -> str:
    """Says how many notes sit in subfolders, which aren't searched; ``""`` if none (gh #271)."""
    n = sum(1 for p in notes_dir.glob("*/**/*.md") if p.is_file()) if notes_dir.is_dir() else 0
    if not n:
        return ""
    return f"{n} note{'s' if n != 1 else ''} in subfolders not searched: only *.md files directly in the notes folder are."


def _ranked_sections(query: str, notes_dir: Path) -> list[str]:
    """Every matching section, best first."""
    if not notes_dir.is_dir():
        return []
    tokens = _tokenize_query(query)
    if not tokens:
        return []
    scored: list[tuple[int, bool, int, str]] = []  # (hit_count, has text, -length, section)
    for path in sorted(notes_dir.glob("*.md")):
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:  # one bad note never hides the rest (gh #257)
            logger.warning("MarkdownProvider: could not read %s: %s", path, exc)
            continue
        for section in _split_into_sections(content):
            lowered = section.lower()
            hits = sum(1 for t in tokens if t in lowered)
            if hits > 0:
                # Prepend the source file so the agent knows where it came from.
                prefixed = f"_From {path.name}:_\n{section}"
                has_text = any(line.strip() and not _SECTION_HEAD.match(line) for line in section.splitlines())
                scored.append((hits, has_text, -len(section), prefixed))
    scored.sort(reverse=True)
    return [entry[-1] for entry in scored]


class MarkdownProvider(MemoryProvider):
    """Recall over ``<HERMES_HOME>/memories/notes/*.md`` via keyword search."""

    name: ClassVar[str] = "markdown"

    def __init__(self, *, notes_dir: Path | None = None, limit: int = 5) -> None:
        """Args:
        notes_dir: Override the default ``<HERMES_HOME>/memories/notes``.
            Tests pass a tmp dir; production resolves from env.
        limit: Max sections to return per ``recall()`` call.
        """
        self._notes_dir = notes_dir
        self._limit = limit

    @classmethod
    def for_home(cls, home: Path) -> MemoryProvider:
        """Recall over ``<home>/memories/notes`` only (gh #285)."""
        return cls(notes_dir=home / "memories" / "notes")

    def setup_session(self, session_id: str, user_id: str | None = None) -> None:
        # Nothing to set up; recall reads files on demand. The session_id /
        # user_id args are kept for ABC compatibility.
        del session_id, user_id

    def recall(self, query: str, mode: RecallMode | Literal["auto"] = "hybrid") -> list[str]:
        # All three modes behave identically here — there's no dialectic /
        # short-vs-long distinction to make against a flat notes corpus.
        # We accept the param for ABC compatibility and to keep config-swap
        # behavior with other providers consistent.
        del mode
        notes_dir = self._notes_dir or _resolve_notes_dir()
        found = _ranked_sections(query, notes_dir)
        if not found:
            skipped = skipped_notes_note(notes_dir)
            return [f"(No notes match. {skipped})"] if skipped else []
        out = found[: self._limit]
        if len(found) > len(out):
            # Without this the model takes what it got for all there is (gh #283).
            out.append(
                f"({len(found) - len(out)} more matching section(s) not shown. Search again with words from the part you need.)"
            )
        return out

    def record_turn(self, role: str, content: str) -> None:
        # Markdown notes are user-curated (or agent-curated via the
        # filesystem tools), not auto-appended on every turn. The frozen-
        # snapshot MemoryToolMiddleware already handles the "agent decides
        # this is worth remembering" path via the `memory` tool.
        del role, content

    def teardown(self) -> None:
        # No handles to release.
        pass


# Self-register on import so the plugin loader picks us up.
register_provider("markdown", MarkdownProvider)


def register(ctx: object) -> None:
    """No-op plugin-loader entry point.

    The plugin loader (SPEC §15) calls ``register(ctx)`` on every discovered
    plugin's ``__init__.py``. We don't *need* it — registration into the
    memory-provider registry already happens at import time via the
    ``register_provider(...)`` call above, and that's what the agent factory
    consults. But the loader's contract requires a callable named ``register``,
    so we provide one that just confirms the import side-effect happened.

    Before v0.1.2 this function was missing, which made the loader log
    ``"Plugin 'markdown-provider' has no callable register()"`` on every
    fresh-install ``plugins list`` — embarrassing.
    """
    del ctx
    if "markdown" not in available_providers():  # pragma: no cover — defensive
        register_provider("markdown", MarkdownProvider)


__all__ = ["MarkdownProvider", "register", "search_notes"]
