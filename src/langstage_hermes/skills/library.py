"""Skill library — filesystem scanner + CRUD over SKILL.md directories.

A *skill* is a directory containing a ``SKILL.md`` file (YAML frontmatter +
markdown body), per the agentskills.io spec. Skills live in one or more
search directories; later directories in the search list win on name
collision (per SPEC §10.2: project > user > bundled means the caller
passes ``[bundled, user, project]`` and the project dir overrides).

This module is intentionally pure: it does not import any langchain or
langgraph machinery. The middleware in ``loader.py`` and the tools in
``tools.py`` wrap this library.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import frontmatter

from langstage_hermes.skills.validator import (
    MAX_DESCRIPTION_LENGTH,
    MAX_NAME_LENGTH,
    signal_errors,
)
from langstage_hermes.skills.validator import (
    validate as validate_frontmatter,
)

# Per-call session id for the audit row (gh #218). A ContextVar, not an attribute,
# because one library is shared by every conversation a host runs through the same
# graph: concurrent runs must not see each other's session. Set by
# ``SkillLibrary.mutation_session`` around a run's mutations (the agent's
# ``skill_manage`` call, the reflection review, the curator); unset means the
# library's own ``set_mutation_context`` default applies.
_SESSION_OVERRIDE: ContextVar[str | None] = ContextVar("hermes_skill_mutation_session", default=None)

# Per-call source label for the audit row (gh #224), scoped the same way and for
# the same reason. Set by ``SkillLibrary.mutation_source`` around the reflection
# review, whose ``skill_manage`` calls are the ones nobody asked for. While set it
# wins over ``set_mutation_context``; a turn the main agent runs concurrently, or
# straight after, is in another context and keeps ``agent``.
_SOURCE_OVERRIDE: ContextVar[str | None] = ContextVar("hermes_skill_mutation_source", default=None)

logger = logging.getLogger(__name__)

__all__ = [
    "BundledSkillError",
    "ExternalSkillError",
    "ReadOnlySkillError",
    "Skill",
    "SkillLibrary",
    "SkillLoadError",
    "format_load_error",
    "is_pinned",
    "skill_search_dirs",
]


# ---------------------------------------------------------------------------
# Platform helpers
# ---------------------------------------------------------------------------

# Map agentskills/Hermes platform strings to ``sys.platform`` prefixes.
_OS_PLATFORM_MAP = {
    "macos": "darwin",
    "linux": "linux",
    "windows": "win32",
}

# Directories we never treat as skills.
_EXCLUDED_DIR_NAMES = frozenset(
    {
        "_archived",
        "node_modules",
        ".git",
        "__pycache__",
        ".venv",
        "venv",
    }
)


def _current_os_platform() -> str:
    """Return the agentskills platform name matching the current OS."""
    sp = sys.platform
    for name, prefix in _OS_PLATFORM_MAP.items():
        if sp.startswith(prefix):
            return name
    return sp


def _current_session_platform() -> str:
    """Resolve the active *session* platform (cli, telegram, cron, ...).

    SPEC §10 uses this for ``skills.platform_disabled`` lookups. Defaults to
    ``"cli"``. ``HERMES_PLATFORM`` wins over ``HERMES_SESSION_PLATFORM``.
    """
    return os.environ.get("HERMES_PLATFORM") or os.environ.get("HERMES_SESSION_PLATFORM") or "cli"


# ---------------------------------------------------------------------------
# Default directory resolution
# ---------------------------------------------------------------------------


def _hermes_home() -> Path:
    """Resolve the user's hermes-home directory."""
    from langstage_hermes.config import hermes_home

    return hermes_home().expanduser()


def _bundled_skills_dir() -> Path:
    """The bundled skills directory shipped *inside* the package.

    ``library.py`` lives at ``langstage_hermes/skills/library.py`` and the
    bundled SKILL.md tree is packaged at ``langstage_hermes/_bundled_skills/``
    (``parent.parent`` is the ``langstage_hermes`` package dir). Resolving it
    relative to the package — not the repo root — works identically in a source
    checkout and an installed wheel. The old ``parents[3] / "skills"`` pointed
    at a nonexistent repo-root ``skills/`` dir, so zero of the bundled skills
    loaded anywhere (gh #-dogfood).
    """
    return Path(__file__).resolve().parent.parent / "_bundled_skills"


def _is_bundled_path(path: Path) -> bool:
    """True when ``path`` lives inside the packaged ``_bundled_skills/`` tree.

    That tree is part of the *installed package* (site-packages, a shared venv, a
    baked image) — shared by every ``HERMES_HOME`` and every user on the
    interpreter — so no per-home operation may move or rewrite anything under it
    (gh #154).
    """
    try:
        Path(path).resolve().relative_to(_bundled_skills_dir().resolve())
    except (ValueError, OSError):
        return False
    return True


class ReadOnlySkillError(ValueError):
    """Base for refusals to change a skill Hermes doesn't own (bundled or external)."""

    skill_name: str


def _same_path(a: Path, b: Path) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return Path(a) == Path(b)


class BundledSkillError(ReadOnlySkillError):
    """Refusal to mutate a skill that ships inside the installed package (gh #154)."""

    def __init__(self, name: str, verb: str = "remove") -> None:
        super().__init__(
            f"{name!r} is a bundled skill shipped inside the installed langstage-hermes package; "
            f"refusing to {verb} it (that would change the install for every HERMES_HOME and user). "
            f'To hide it, add it to `skills.disabled` (e.g. `[skills] disabled = ["{name}"]` in '
            f"langstage-hermes.toml, or LANGSTAGE_HERMES_SKILLS_DISABLED={name})."
        )
        self.skill_name = name


class ExternalSkillError(ReadOnlySkillError):
    """Refusal to write into ``skills.external_dirs`` (gh #241).

    External dirs are extra *discovery* sources, typically a team-shared skills
    checkout or a read-only mount. Hermes reads them but never creates, edits,
    pins or archives anything there: those files belong to that checkout.
    """

    def __init__(self, name: str, directory: Path, verb: str = "modify") -> None:
        super().__init__(
            f"{name!r} comes from a shared skills directory ({directory}); refusing to {verb} it there "
            f"(skills.external_dirs, and the project's skills when hermes_home is set in code, are "
            f"read-only to Hermes). Change it in that directory, or hide it with "
            f'`skills.disabled` (e.g. `[skills] disabled = ["{name}"]`).'
        )
        self.skill_name = name
        self.directory = directory


def _hermes_meta(frontmatter_data: dict[str, Any]) -> dict[str, Any]:
    """The ``metadata.hermes`` block (SPEC §9) of a parsed frontmatter dict, or ``{}``."""
    meta = frontmatter_data.get("metadata")
    hermes = meta.get("hermes") if isinstance(meta, dict) else None
    return hermes if isinstance(hermes, dict) else {}


def is_pinned(frontmatter_data: dict[str, Any]) -> bool:
    """Whether a skill's frontmatter pins it (exempt from the curator lifecycle).

    The canonical location is ``metadata.hermes.pinned`` — what ``skill_manage(pin)``,
    ``curator pin``, the validator and SPEC §9 all use. The legacy top-level
    ``hermes.pinned`` that ``curator pin`` wrote before gh #119 is still honored so
    a pin made with an older version keeps protecting the skill.
    """
    if bool(_hermes_meta(frontmatter_data).get("pinned")):
        return True
    legacy = frontmatter_data.get("hermes")
    return isinstance(legacy, dict) and bool(legacy.get("pinned"))


def _default_search_dirs() -> list[Path]:
    """Default ordered search dirs: bundled < user < project (later wins)."""
    dirs: list[Path] = []
    bundled = _bundled_skills_dir()
    if bundled.exists():
        dirs.append(bundled)
    user_dir = _hermes_home() / "skills"
    dirs.append(user_dir)
    project_dir = Path.cwd() / ".langstage-hermes" / "skills"
    if project_dir.exists():
        dirs.append(project_dir)
    return dirs


def skill_search_dirs(cfg: Any, *, home: Path | None = None) -> tuple[list[Path], list[Path]]:
    """The skill search dirs and which of them are ``skills.external_dirs``.

    Resolution order matches SPEC §10.2 — later wins on name collision:
    bundled < ``<HERMES_HOME>/skills`` < project shadow < external dirs.
    External dirs are discovery-only: the library never writes into them
    (gh #241), so new skills land in the project shadow if there is one, else
    ``<HERMES_HOME>/skills`` — the same place ``skills install`` puts them.
    The agent and the CLI both build their library from this one function.
    For a config with its own home (``overrides={"hermes_home": ...}``) the project
    shadow is discovery-only too (gh #285).

    ``cfg`` is a resolved :class:`~langstage_hermes.config.HermesConfig`;
    ``home`` overrides ``cfg.hermes_home`` for the user dir.
    """
    dirs: list[Path] = []
    # One source of truth for the packaged tree, so SkillLibrary's bundled guard
    # (gh #154) recognizes exactly the dir listed here.
    bundled = _bundled_skills_dir()
    if bundled.is_dir():
        dirs.append(bundled)
    # User-global.
    dirs.append((home if home is not None else cfg.hermes_home) / "skills")
    # Project shadow.
    project = Path.cwd() / ".langstage-hermes" / "skills"
    external: list[Path] = []
    if project.is_dir():
        dirs.append(project)
        # Every home in this process sees the project's skills. A config with its own
        # home reads them but writes only to that home, or a skill learned with one
        # person would reach the next (gh #285).
        if cfg.home_override is not None and not _same_path(project, dirs[-2]):
            external.append(project)
    own = [d for d in dirs if d not in external]
    # Extra dirs from config. One that is really the user or project dir (an
    # external_dirs entry pointing at HERMES_HOME/skills) stays writable.
    for extra in cfg.skills_external_dirs:
        path = Path(extra).expanduser()
        dirs.append(path)
        if not any(_same_path(path, d) for d in own):
            external.append(path)
    return dirs, external


# ---------------------------------------------------------------------------
# Parse failures — one vocabulary, shared by every surface
# ---------------------------------------------------------------------------
#
# A SKILL.md whose YAML frontmatter won't parse is *dropped* from ``list()``:
# it disappears from ``skills list`` and from the live agent. That is the right
# behaviour (one bad file must not take down the other 26 skills) but it has to
# be **said out loud** — silence is the defect (gh #81).
#
# ``validate_all()`` (behind ``skills audit``) already detected and worded this
# exact failure. Rather than grow a second copy of "how do we spot and phrase a
# parse failure" for the warning path — the triplication #78 had to unwind —
# both surfaces are built from the three primitives below.


def _error_key(parent_dir_name: str) -> str:
    """The ``validate_all()`` / ``skills audit`` key for a skill with no usable
    ``name``: ``__error__/<parent dir>``. Shared so a warning and an audit row
    name the same thing and a user can connect the two."""
    return f"__error__/{parent_dir_name}"


def _parse_failure(exc: BaseException) -> str:
    """The canonical wording for an unparseable SKILL.md."""
    return f"parse failure: {exc}"


@dataclass(frozen=True)
class SkillLoadError:
    """A SKILL.md that was skipped, and is therefore absent from ``list()``.

    Either its YAML frontmatter would not parse (gh #81), or it parsed but has no
    ``description`` or no body, so the agent could neither judge nor load it
    (gh #132). The same file fails ``skills validate`` / ``skills audit``.

    Collected on :attr:`SkillLibrary.load_errors` by every scan so callers can
    surface the omission on their own channel (``click.echo(err=True)`` for the
    CLI, ``logging`` for the agent runtime) instead of each re-deriving it.

    Attributes:
        path: Absolute path to the offending SKILL.md.
        parent_name: Name of the directory containing it.
        message: ``"parse failure: <exception>"`` or the validator's own
            ``"description: ..."`` / ``"body: ..."`` error — identical to the
            string ``validate_all()`` records, so ``skills audit`` and the
            warning agree verbatim.
    """

    path: Path
    parent_name: str
    message: str

    @property
    def key(self) -> str:
        """The ``__error__/<dir>`` key ``skills audit`` reports this under."""
        return _error_key(self.parent_name)


def format_load_error(err: SkillLoadError) -> str:
    """Render a one-line, ASCII-only diagnostic for a dropped skill.

    Names the directory, the file and the parse error so the message is
    actionable, and points at ``skills audit`` for the full report. Whitespace
    is collapsed because a ``yaml.scanner.ScannerError`` stringifies to four
    lines — fine in ``audit``'s indented block, unusable as a warning. ASCII
    only: this CLI runs on Windows cp1252 consoles where a stray non-ASCII
    glyph raises ``UnicodeEncodeError``.
    """
    detail = " ".join(err.message.split())
    kind = "unparseable" if err.message.startswith("parse failure:") else "invalid"
    return (
        f"skipping {kind} skill '{err.parent_name}' at {err.path}: {detail} "
        f"-- it is absent from `skills list` and from the agent; "
        f"run `langstage-hermes skills audit` for the full report ({err.key})"
    )


# ---------------------------------------------------------------------------
# Skill dataclass
# ---------------------------------------------------------------------------


@dataclass
class Skill:
    """A single skill loaded from disk.

    Attributes:
        name: The ``name`` frontmatter field (canonical identifier).
        description: The ``description`` frontmatter field, possibly truncated
            to ``MAX_DESCRIPTION_LENGTH``.
        body: The markdown body of SKILL.md (everything after the frontmatter).
        path: Absolute path to the SKILL.md file.
        metadata: Full parsed frontmatter dict.
        category: Top-level subdirectory under a search dir (e.g.
            ``"software-development"``), if any.
        platforms: Optional list of OS platforms the skill targets.
        version: Optional Hermes extension.
        pinned: Convenience accessor for ``metadata.hermes.pinned``.
    """

    name: str
    description: str
    body: str
    path: Path
    metadata: dict[str, Any] = field(default_factory=dict)
    category: str | None = None
    platforms: list[str] | None = None
    version: str | None = None
    # The skills.external_dirs entry this skill was loaded from, or None (gh #241).
    external_dir: Path | None = None

    @property
    def directory(self) -> Path:
        """The directory that contains SKILL.md."""
        return self.path.parent

    @property
    def pinned(self) -> bool:
        return is_pinned(self.metadata)

    @property
    def lifecycle(self) -> str | None:
        """Curator lifecycle marker (``metadata.hermes.lifecycle``), e.g. ``"stale"``."""
        value = _hermes_meta(self.metadata).get("lifecycle")
        return value if isinstance(value, str) else None

    @property
    def bundled(self) -> bool:
        """True when this skill ships inside the installed package (read-only; gh #154)."""
        return _is_bundled_path(self.path)

    @property
    def external(self) -> bool:
        """True when this skill lives in a ``skills.external_dirs`` entry (read-only; gh #241)."""
        return self.external_dir is not None


# ---------------------------------------------------------------------------
# SkillLibrary
# ---------------------------------------------------------------------------


class SkillLibrary:
    """Filesystem-backed library of skills.

    Args:
        dirs: Ordered list of search directories. Later entries win on
            name collision. If omitted, uses the default set
            (bundled + user + project — see :func:`_default_search_dirs`).
        config: Optional dict shaped like ``{"disabled": [...],
            "platform_disabled": {"<platform>": [...]}}`` — see SPEC §2.
        audit_log: Optional :class:`~langstage_hermes.skills.audit.SkillAuditLog`.
            When provided, every successful ``write()`` / ``delete()``
            appends a row capturing the full SKILL.md before+after so
            the change can be diffed and rolled back. Pass ``None`` for
            test fixtures and read-only callers.
        external_dirs: The entries of ``dirs`` that come from
            ``skills.external_dirs``. They are searched like any other dir but
            are read-only: new skills never land there, and patching, pinning
            or archiving a skill that lives there raises
            :class:`ExternalSkillError` (gh #241).

    The library performs no caching across calls — every ``list()`` /
    ``get()`` re-scans disk. The prompt builder in ``prompt.py`` adds the
    LRU + disk cache on top, keyed on file mtimes.
    """

    def __init__(
        self,
        dirs: list[Path] | None = None,
        *,
        config: dict[str, Any] | None = None,
        audit_log: Any = None,
        external_dirs: list[Path] | None = None,
    ) -> None:
        self.dirs: list[Path] = [Path(d) for d in (dirs if dirs is not None else _default_search_dirs())]
        self.external_dirs: list[Path] = [Path(d) for d in (external_dirs or [])]
        self.config: dict[str, Any] = config or {}
        # Typed as Any so audit.py doesn't have to be imported eagerly at
        # library import time — the library is used in read-only contexts
        # (tests, validators) that should not pay for sqlite startup.
        self.audit_log: Any = audit_log
        # Per-call provenance overrides. The default values are picked up
        # by record-write/delete; callers can swap them in for a single
        # mutation using ``set_mutation_context``.
        self._mutation_source: str | None = None
        self._mutation_session_id: str | None = None
        self._mutation_tool_call_id: str | None = None
        # SKILL.md files the last scan had to drop. Refreshed by every
        # ``list()``; read by the CLI and the agent factory to warn about the
        # omission (gh #81). Empty until the first scan.
        self.load_errors: list[SkillLoadError] = []
        # Audit id of the most recent mutation (``None`` if it wasn't logged), so
        # `skills remove` can print the exact `audit rollback <name> <id>` (gh #157).
        self.last_mutation_id: int | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def list(self) -> list[Skill]:
        """Return all skills visible under the current platform/config.

        Filter rules (any condition removes the skill):

        1. ``name`` in ``config["disabled"]``
        2. ``name`` in ``config["platform_disabled"][<session_platform>]``
        3. ``platforms`` field set and does NOT include current OS platform

        On name collisions across directories, the *later* search dir wins
        (matches SPEC §10.2 ordering when caller passes [bundled, user, project]).

        Unparseable SKILL.md files are skipped rather than raised — one bad file
        must not hide the rest of the library — but each is recorded on
        :attr:`load_errors` so the caller can say so (gh #81).
        """
        self.load_errors = []
        disabled = set(self.config.get("disabled", []) or [])
        platform_disabled_map = self.config.get("platform_disabled", {}) or {}
        session_platform = _current_session_platform()
        platform_disabled = set(platform_disabled_map.get(session_platform, []) or [])
        current_os = _current_os_platform()

        # name -> Skill; later dirs overwrite earlier ones.
        seen: dict[str, Skill] = {}
        for directory in self.dirs:
            if not directory.exists():
                continue
            for skill in self._scan_directory(directory):
                if skill.platforms and current_os not in skill.platforms:
                    continue
                if skill.name in disabled or skill.name in platform_disabled:
                    continue
                seen[skill.name] = skill

        return sorted(seen.values(), key=lambda s: (s.category or "", s.name))

    def get(self, name: str) -> Skill | None:
        """Find a single skill by name.

        Resolution mirrors ``list()`` ordering (later dir wins).
        """
        for skill in self.list():
            if skill.name == name:
                return skill
        return None

    def set_mutation_context(
        self,
        *,
        source: str | None = None,
        session_id: str | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        """Stash provenance fields the audit log should record on the next
        mutation. Callers (the agent's ``skill_manage`` tool, the CLI's
        ``audit rollback``) set these before invoking ``write`` / ``delete``.

        The fields stay set until explicitly cleared or overridden — they
        are not auto-reset after a single mutation. That matches the way
        we use them: a tool handler sets them once and may issue several
        related writes (e.g. ``write_file`` then a follow-up validate).
        """
        if source is not None:
            self._mutation_source = source
        if session_id is not None:
            self._mutation_session_id = session_id
        if tool_call_id is not None:
            self._mutation_tool_call_id = tool_call_id

    @staticmethod
    @contextmanager
    def mutation_session(session_id: str | None) -> Iterator[None]:
        """Attribute every mutation inside the block to ``session_id`` (gh #218).

        ``None`` or ``""`` leaves the current attribution in place, so a caller
        without a session (the review fork's own tool call) doesn't undo the one
        its parent set. Scoped to the current context: concurrent runs that share
        this library each keep their own session.
        """
        if not session_id:
            yield
            return
        token = _SESSION_OVERRIDE.set(session_id)
        try:
            yield
        finally:
            _SESSION_OVERRIDE.reset(token)

    @staticmethod
    @contextmanager
    def mutation_source(source: str | None) -> Iterator[None]:
        """Label every mutation inside the block ``source`` in the audit log (gh #224).

        For a caller that runs someone else's ``skill_manage`` calls, such as the
        reflection review: the tool stamps ``agent`` on the shared library, and
        this says who is really behind the call. ``None`` or ``""`` leaves the
        current label in place. Scoped to the current context, like
        :meth:`mutation_session`, so it can't leak into another run or outlive
        the block.
        """
        if not source:
            yield
            return
        token = _SOURCE_OVERRIDE.set(source)
        try:
            yield
        finally:
            _SOURCE_OVERRIDE.reset(token)

    def _record_mutation(
        self,
        *,
        skill_name: str,
        action: str,
        skill_path: Path | None,
        before_content: bytes | None,
        after_content: bytes | None,
    ) -> int | None:
        """Best-effort write to the audit log. Failure is logged but never
        raised — the actual file mutation already succeeded by the time
        this is called, and breaking the caller because we can't write to
        the log would be worse than a missing audit row.

        Returns the new mutation id (also kept on :attr:`last_mutation_id`), or
        ``None`` when there is no audit log or the write failed."""
        self.last_mutation_id = None
        if self.audit_log is None:
            return None
        try:
            self.last_mutation_id = self.audit_log.record(
                skill_name=skill_name,
                action=action,
                before_content=before_content,
                after_content=after_content,
                source=_SOURCE_OVERRIDE.get() or self._mutation_source,
                session_id=_SESSION_OVERRIDE.get() or self._mutation_session_id,
                tool_call_id=self._mutation_tool_call_id,
                skill_path=skill_path,
            )
        except Exception:
            logger.warning("Failed to record %s mutation for skill %s", action, skill_name, exc_info=True)
        return self.last_mutation_id

    def write(
        self,
        name: str,
        frontmatter_data: dict[str, Any],
        body: str,
        *,
        category: str | None = None,
        target_dir: Path | None = None,
        audit_action: str | None = None,
    ) -> Path:
        """Create or overwrite ``<dir>/<category>/<name>/SKILL.md``.

        Writes to the *last* writable search dir (the user/project dir)
        unless ``target_dir`` is supplied. Validates the frontmatter first
        and raises ``ValueError`` on failure.

        Args:
            audit_action: Override the action label recorded in the audit
                log (e.g. ``"create"`` vs ``"write_file"`` vs ``"patch"``).
                Defaults to ``"write_file"`` for an overwrite of an
                existing skill, ``"create"`` for a new one.

        Returns the path to the written SKILL.md.
        """
        # Ensure the supplied name matches frontmatter
        frontmatter_data = dict(frontmatter_data)
        frontmatter_data.setdefault("name", name)
        if frontmatter_data.get("name") != name:
            raise ValueError(f"frontmatter name {frontmatter_data.get('name')!r} does not match supplied name {name!r}")

        errors = validate_frontmatter(frontmatter_data, parent_dir_name=name, body=body)
        if errors:
            raise ValueError(f"SKILL.md frontmatter for {name!r} is invalid:\n- " + "\n- ".join(errors))

        # An existing skill of this name in an external dir outranks anything we'd
        # write to the user dir, so writing a copy would silently change nothing;
        # writing into the external dir would change someone else's checkout (gh #241).
        existing = self.get(name)
        if existing is not None and existing.external_dir is not None:
            raise ExternalSkillError(name, existing.external_dir, verb="overwrite")
        if target_dir is not None and (ext := self._external_dir_for(Path(target_dir))) is not None:
            raise ExternalSkillError(name, ext, verb="write")
        base = Path(target_dir) if target_dir is not None else self._default_write_dir()
        if category is not None:
            _check_category(category, existing=_is_segment(category) and (base / category).is_dir())
        skill_root = base / category / name if category else base / name
        skill_md = skill_root / "SKILL.md"
        # `category` (and on a re-write, the dirs already on disk) can come from the
        # model, so the final path must resolve inside the write dir: a symlinked
        # category or skill dir is caught here too, not only `..` (gh #191).
        _check_contained(skill_md, base)
        skill_root.mkdir(parents=True, exist_ok=True)

        before_content = skill_md.read_bytes() if skill_md.exists() else None
        post = frontmatter.Post(body, **frontmatter_data)
        text = frontmatter.dumps(post)
        # POSIX text file: end with a newline. frontmatter.dumps() doesn't, so every
        # agent-written SKILL.md lacked one and `audit diff` ran the last removed
        # line into the next added one (gh #153).
        if not text.endswith("\n"):
            text += "\n"
        after_bytes = text.encode("utf-8")
        skill_md.write_bytes(after_bytes)

        action = audit_action or ("create" if before_content is None else "write_file")
        self._record_mutation(
            skill_name=name,
            action=action,
            skill_path=skill_md,
            before_content=before_content,
            after_content=after_bytes,
        )
        return skill_md

    def shadow_bundled(self, name: str) -> Skill | None:
        """Copy-on-write: return an editable copy of ``name`` that is never bundled.

        A bundled skill lives inside the installed package, so a content edit
        (``skill_manage`` patch / write_file) must not touch it (gh #154). The
        documented override model is shadowing (SPEC §10.2: project > user >
        bundled, later wins), so the whole skill directory — scripts and assets
        included — is copied to ``<write dir>/[<category>/]<name>/`` and the
        caller edits that copy. A non-bundled skill is returned as-is; ``None``
        when no such skill exists.
        """
        skill = self.get(name)
        if skill is None or not skill.bundled:
            return skill
        base = self._default_write_dir()
        dest = base / skill.category / skill.directory.name if skill.category else base / skill.directory.name
        if not dest.exists():
            shutil.copytree(skill.directory, dest)
        shadow = self.get(name)
        if shadow is None or shadow.bundled:  # pragma: no cover - write dir always outranks bundled
            raise BundledSkillError(name, verb="modify")
        return shadow

    def update_frontmatter(self, name: str, frontmatter_data: dict[str, Any], *, audit_action: str) -> Path:
        """Rewrite an existing skill's frontmatter in place, keeping its body.

        Unlike :meth:`write`, the SKILL.md stays exactly where it is (no
        ``category``/``target_dir`` re-derivation), which is what metadata-only
        changes — pin/unpin, the curator's ``stale`` marker — need. Validates
        first (``ValueError``), refuses bundled skills (:class:`BundledSkillError`),
        and records an audit row under ``audit_action``.
        """
        skill = self.get(name)
        if skill is None:
            raise ValueError(f"skill {name!r} not found")
        if skill.bundled:
            raise BundledSkillError(name, verb="modify")
        if skill.external_dir is not None:
            raise ExternalSkillError(name, skill.external_dir)
        errors = validate_frontmatter(frontmatter_data, parent_dir_name=skill.name)
        if errors:
            raise ValueError(f"SKILL.md frontmatter for {name!r} is invalid:\n- " + "\n- ".join(errors))
        before_content = skill.path.read_bytes()
        after_bytes = frontmatter.dumps(frontmatter.Post(skill.body, **frontmatter_data)).encode("utf-8")
        skill.path.write_bytes(after_bytes)
        self._record_mutation(
            skill_name=name,
            action=audit_action,
            skill_path=skill.path,
            before_content=before_content,
            after_content=after_bytes,
        )
        return skill.path

    def delete(self, name: str) -> bool:
        """Archive a skill to ``<dir>/_archived/<name>-<timestamp>/``.

        Returns ``True`` if the skill was found and archived, ``False`` if no
        such skill exists. Raises :class:`BundledSkillError` when ``name``
        resolves to a bundled skill (no user/project shadow): that directory is
        part of the installed package, so archiving it would delete it for every
        ``HERMES_HOME`` on the interpreter (gh #154). Hide a bundled skill with
        ``skills.disabled`` instead.
        """
        skill = self.get(name)
        if skill is None:
            return False
        if skill.bundled:
            raise BundledSkillError(name)
        if skill.external_dir is not None:
            raise ExternalSkillError(name, skill.external_dir, verb="archive")

        # Snapshot the SKILL.md before moving so the audit log can record
        # the pre-delete content (recovery aid — rollback uses this).
        before_content = skill.path.read_bytes() if skill.path.exists() else None
        original_path = skill.path

        # Archive under the writable dir of origin (which is `skill.directory`'s
        # nearest search-dir ancestor).
        origin_search_dir = self._find_search_dir_for(skill.path)
        if origin_search_dir is None:
            # Couldn't locate the search dir — fall back to default writable dir.
            origin_search_dir = self._default_write_dir()

        archive_root = origin_search_dir / "_archived"
        archive_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        dest = archive_root / f"{skill.name}-{stamp}"
        shutil.move(str(skill.directory), str(dest))

        self._record_mutation(
            skill_name=name,
            action="delete",
            skill_path=original_path,
            before_content=before_content,
            after_content=None,
        )
        return True

    def record_install(self, name: str, skill_path: Path) -> None:
        """Log a ``create`` mutation for a skill installed out-of-band.

        The CLI's ``skills install`` may copy a skill's support files (scripts +
        assets, not just SKILL.md — gh #159 limits which), so it can't go
        through ``write()`` — but it
        should still land an audit row so ``audit log`` shows it and the install
        is consistent with an agent-side ``create`` (rollback then points the
        user at ``delete``, the same as any other create). Best-effort. (gh #31)
        """
        after = skill_path.read_bytes() if skill_path.exists() else None
        self._record_mutation(
            skill_name=name,
            action="create",
            skill_path=skill_path,
            before_content=None,
            after_content=after,
        )

    def validate_all(self) -> dict[str, list[str]]:
        """Validate every SKILL.md under every search dir.

        Returns ``{skill_name: [errors...]}``. Skills whose frontmatter has no
        valid ``name`` are keyed by their parent dir name with a ``__error__``
        prefix.
        """
        results: dict[str, list[str]] = {}
        for directory in self.dirs:
            if not directory.exists():
                continue
            for skill_md in self._iter_skill_md_files(directory):
                parent_name = skill_md.parent.name
                try:
                    post = frontmatter.load(skill_md)
                    meta = dict(post.metadata)
                except Exception as exc:
                    results[_error_key(parent_name)] = [_parse_failure(exc)]
                    continue
                errors = validate_frontmatter(meta, parent_dir_name=parent_name, body=post.content)
                key = meta.get("name") or _error_key(parent_name)
                results[key] = errors
        return results

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _default_write_dir(self) -> Path:
        """The last writable directory in the search list (highest precedence).

        Per SPEC §10.2: bundled < user < project — the caller is expected to
        order them so that the last writable entry is the one new skills should
        land in. Bundled (inside the package) and ``external_dirs`` (someone
        else's checkout, gh #241) are never written to, even though external
        dirs come last for read precedence. Falls back to ``$HERMES_HOME/skills``.
        """
        for directory in reversed(self.dirs):
            # Bundled lives inside the package source tree; external dirs are read-only.
            if directory != _bundled_skills_dir() and not self._is_external_dir(directory):
                directory.mkdir(parents=True, exist_ok=True)
                return directory
        fallback = _hermes_home() / "skills"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback

    def _is_external_dir(self, directory: Path) -> bool:
        return any(_same_path(directory, ext) for ext in self.external_dirs)

    def _external_dir_for(self, path: Path) -> Path | None:
        """The ``external_dirs`` entry that contains ``path``, or ``None``."""
        for ext in self.external_dirs:
            try:
                Path(path).resolve().relative_to(ext.resolve())
            except (ValueError, OSError):
                continue
            return ext
        return None

    def _find_search_dir_for(self, path: Path) -> Path | None:
        for directory in self.dirs:
            try:
                path.resolve().relative_to(directory.resolve())
                return directory
            except (ValueError, OSError):
                continue
        return None

    def _scan_directory(self, directory: Path) -> Iterator[Skill]:
        for skill_md in self._iter_skill_md_files(directory):
            try:
                skill = self._load_skill(skill_md, base_dir=directory)
            except Exception as exc:
                # Record, don't raise, and don't emit here: ``list()`` is called
                # on *every* model call by SkillLoaderMiddleware, so warning from
                # inside the scan would repeat the same line for the whole
                # session. The two production callers (the CLI's `skills list`,
                # agent.py's one-shot build-time scan) each surface
                # ``load_errors`` once, on their own channel. (gh #81)
                self.load_errors.append(
                    SkillLoadError(
                        path=skill_md,
                        parent_name=skill_md.parent.name,
                        message=_parse_failure(exc),
                    )
                )
                logger.debug("skipping unparseable skill at %s: %s", skill_md, exc)
                continue
            if skill is None:
                continue
            # A skill with no description (nothing for the boot index to match on)
            # or no body (nothing for skill_view to load) is rejected by `skills
            # validate` / `audit` / `install`; the loader agrees and skips it with a
            # note instead of advertising a signal-less entry (gh #129, #132).
            problems = signal_errors(skill.metadata, skill.body)
            if problems:
                self.load_errors.append(
                    SkillLoadError(path=skill_md, parent_name=skill_md.parent.name, message="; ".join(problems))
                )
                logger.debug("skipping invalid skill at %s: %s", skill_md, problems)
                continue
            yield skill

    @staticmethod
    def _iter_skill_md_files(directory: Path) -> Iterator[Path]:
        """Yield all SKILL.md files under ``directory``, skipping excluded dirs.

        Exclusions are matched against the path **relative to** ``directory`` —
        i.e. junk dirs *inside* the skill tree (``.venv``, ``node_modules``,
        ``__pycache__`` …). They must NOT be matched against the absolute path,
        or the install *prefix* collides with them: a package installed into a
        venv named ``.venv`` (e.g. the README's ``uv venv .venv``) would have
        ``.venv`` in every bundled skill's absolute path and load ZERO skills
        (gh #-dogfood).
        """
        directory = Path(directory)
        for skill_md in directory.rglob("SKILL.md"):
            try:
                rel_parts = set(skill_md.relative_to(directory).parts)
            except ValueError:  # pragma: no cover - rglob result is always under directory
                rel_parts = set(skill_md.parts)
            if rel_parts & _EXCLUDED_DIR_NAMES:
                continue
            yield skill_md

    def _load_skill(self, skill_md: Path, *, base_dir: Path) -> Skill | None:
        post = frontmatter.load(skill_md)
        meta = dict(post.metadata)

        raw_name = meta.get("name")
        if not isinstance(raw_name, str) or not raw_name:
            # Fall back to parent dir name — better to surface in listings than skip.
            raw_name = skill_md.parent.name
        name = raw_name[:MAX_NAME_LENGTH]

        description = meta.get("description", "")
        if not isinstance(description, str):
            description = str(description)
        if len(description) > MAX_DESCRIPTION_LENGTH:
            description = description[: MAX_DESCRIPTION_LENGTH - 3] + "..."

        category = _extract_category(skill_md, base_dir=base_dir)

        platforms_raw = meta.get("platforms")
        platforms: list[str] | None = None
        if isinstance(platforms_raw, (list, tuple)):
            platforms = [str(p) for p in platforms_raw if isinstance(p, str)]
        elif isinstance(platforms_raw, str):
            platforms = [platforms_raw]

        version_raw = meta.get("version")
        version = str(version_raw) if isinstance(version_raw, str) else None

        return Skill(
            name=name,
            description=description,
            body=post.content,
            path=skill_md,
            metadata=meta,
            category=category,
            platforms=platforms,
            version=version,
            external_dir=base_dir if self._is_external_dir(base_dir) else None,
        )


# Device names Windows reserves in every directory (with or without an extension).
_WINDOWS_RESERVED = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
)


def _is_segment(category: Any) -> bool:
    """True for one directory name: no separators, drive, ``.``/``..`` or control characters."""
    return (
        isinstance(category, str)
        and bool(category.strip())
        and category not in {".", ".."}
        and not any(c in category for c in "/\\:")
        and not any(ord(c) < 32 for c in category)
    )


def _check_category(category: str, *, existing: bool = False) -> None:
    """Raise ``ValueError`` unless ``category`` is one plain directory name.

    A category is the top-level dir under a search dir (``_extract_category``),
    so it's a single segment: no separators, ``..``, drive or absolute forms,
    and never a dir the scan skips (``_archived``, ``.git`` …), which would
    leave the skill invisible to ``skills list`` (gh #191). A *new* category
    must also be a portable name (no leading ``.``/``_``, trailing dot or
    space, or Windows device name); an ``existing`` one is left as named.
    """
    problem = None
    if not _is_segment(category):
        problem = "must be a single directory name (no path separators, '..', ':' or control characters)"
    elif category in _EXCLUDED_DIR_NAMES:
        problem = "is a reserved directory name"
    elif existing:
        pass
    elif category[0] in "._" or category[-1] in ". ":
        problem = "must not start with '.' or '_' or end with '.' or a space"
    elif category.partition(".")[0].lower() in _WINDOWS_RESERVED:
        problem = "is a reserved directory name"
    elif len(category) > MAX_NAME_LENGTH:
        problem = f"must be at most {MAX_NAME_LENGTH} characters"
    if problem:
        raise ValueError(f"category {category!r} {problem}")


def _check_contained(path: Path, base: Path) -> None:
    """Raise ``ValueError`` unless ``path`` resolves (symlinks followed) inside ``base``."""
    try:
        path.resolve().relative_to(base.resolve())
    except (ValueError, OSError):
        raise ValueError(f"refusing to write outside the skill library: {path}") from None


def _extract_category(skill_md: Path, *, base_dir: Path) -> str | None:
    """Top-level subdir under the search dir is the category.

    Example: ``<dir>/software-development/git-workflow/SKILL.md`` -> ``"software-development"``.
    A skill placed directly under the search dir (``<dir>/foo/SKILL.md``) has
    no category.
    """
    try:
        rel = skill_md.relative_to(base_dir)
    except ValueError:
        return None
    parts = rel.parts
    # parts = (category?, ..., skill_dir, "SKILL.md")
    if len(parts) >= 3:
        return parts[0]
    return None
