"""`HermesConfig` — full TOML/env-resolved configuration for ``langstage-hermes``.

Extends ``langstage_core.host.HostConfig`` so we inherit the cross-host
``DEEPAGENT_AGENT_SPEC`` / workspace / port / debug / title plumbing, and adds
every Hermes-specific knob enumerated in SPEC §2 (model / agent / memory /
skills / compression / curator / cron / plugins).

Resolution chain (lowest to highest precedence):

    defaults  <  $HERMES_HOME/config.toml  <  ./langstage-hermes.toml
              <  LANGSTAGE_HERMES_* env vars  <  explicit overrides

(The global config lives under ``HERMES_HOME`` — ``$HERMES_HOME/config.toml``,
default ``~/.langstage-hermes/config.toml`` — so it moves with a custom
``HERMES_HOME`` rather than staying at the default path.)

(The legacy ``DEEPAGENT_HERMES_*`` spelling still resolves as a fallback and
emits a ``DeprecationWarning``; the canonical ``LANGSTAGE_HERMES_*`` wins.)

The base class' resolution chain still loads ``deepagents.toml`` first, so
shared keys (agent_spec, workspace, ...) keep working unchanged. Hermes-specific
keys live only in ``langstage-hermes.toml``.

Discoverability: ``HermesConfig.resolve().describe()`` prints every field with
its source and the env var / TOML key that sets it.
"""

from __future__ import annotations

import difflib
import os
import sys
import warnings
from collections.abc import Callable
from dataclasses import MISSING, InitVar, dataclass, field, fields
from pathlib import Path
from typing import Any, ClassVar

from langstage_core.host.config import (
    HostConfig,
    _coerce,
    _deep_merge,
    _env_bool,
    _env_bool_strict,
    _env_pair,
    _get_dotted,
    _load_toml_layers,
    _malformed_toml,
    _malformed_toml_errors,
    _normalize_path_value,
    _read_toml,
    _value_issue,
    _warn_legacy_env,
    _warn_malformed_env_value,
    _warn_malformed_toml_value,
    _warned_legacy_toml,
)

try:  # langstage-core >= 1.0.57
    from langstage_core.host.config import _warn_malformed_override
except ImportError:  # pragma: no cover - older core: same one-line note, local copy

    def _warn_malformed_override(field: str, value: Any, exc: Exception, kept: Any, kept_src: str = "default") -> None:
        kept_desc = f"default {kept!r}" if kept_src == "default" else f"{kept!r} ({kept_src})"
        print(
            f"note: ignoring malformed override {field}={value!r} ({type(exc).__name__}: {exc}); using {kept_desc} instead.",
            file=sys.stderr,
        )

# ── Hermes TOML locations ────────────────────────────────────────────

# The global config's DEFAULT location. The *effective* path honors HERMES_HOME —
# it is `hermes_home() / "config.toml"` (see `_hermes_global_toml_path`), so it moves
# with a custom HERMES_HOME; this constant only names where it lives by default.
HERMES_GLOBAL_TOML = Path.home() / ".langstage-hermes" / "config.toml"
HERMES_PROJECT_TOML = "langstage-hermes.toml"
# Pre-rename locations, still honoured. The legacy home dir keeps winning for
# existing installs so skills/memories/state are never orphaned by an upgrade.
LEGACY_HERMES_HOME = Path.home() / ".deepagent-hermes"
LEGACY_HERMES_PROJECT_TOML = "deepagent-hermes.toml"


def hermes_home_override() -> str | None:
    """The home directory the user set via env, or ``None`` when none is set.

    Order: ``LANGSTAGE_HERMES_HOME`` > ``HERMES_HOME`` > legacy
    ``DEEPAGENT_HERMES_HOME``. The legacy alias ranks LAST, so a stale value left
    over from the old ``deepagent-hermes`` package can no longer silently redirect
    every skill / memory / ``state.db`` write away from the documented
    ``HERMES_HOME``; when it is the one that resolves, it gets the same one-time
    deprecation notice as every other legacy ``DEEPAGENT_*`` variable, through
    core's ``_warn_legacy_env`` (so ``LANGSTAGE_SUPPRESS_LEGACY_NOTICE`` silences it
    too) (gh #145). This is the single place the env precedence lives; every
    home resolver in the package goes through it.

    A leading ``~`` / ``~user`` is expanded here. Shells only expand an unquoted
    ``~``, so ``.env`` files, Docker ``ENV``, systemd units and quoted exports
    hand it over literally, and it used to become a directory named ``~`` under
    the cwd, splitting skills / memory / ``state.db`` per working directory
    (gh #202).
    """
    canonical = os.getenv("LANGSTAGE_HERMES_HOME") or os.getenv("HERMES_HOME")
    if canonical:
        return os.path.expanduser(canonical)
    legacy = os.getenv("DEEPAGENT_HERMES_HOME")
    if legacy:
        _warn_legacy_env("DEEPAGENT_HERMES_HOME", "HERMES_HOME (or LANGSTAGE_HERMES_HOME)")
        return os.path.expanduser(legacy)
    return None


def stray_tilde_home(cwd: Path | None = None) -> Path | None:
    """A literal ``<cwd>/~`` directory left by a pre-0.4.53 unexpanded ``HERMES_HOME``.

    Before gh #202, ``HERMES_HOME="~/.langstage-hermes"`` (quoted, or from a
    ``.env`` file) wrote skills, memory and ``state.db`` under ``<cwd>/~/``.
    ``doctor`` reports it so the user can move the data into the real home; it is
    never migrated or deleted automatically. Returns the ``~`` directory when it
    holds a Hermes home, else ``None``.
    """
    stray = (cwd or Path.cwd()) / "~"
    try:
        if not stray.is_dir():
            return None
        for name in (".langstage-hermes", ".deepagent-hermes"):
            if (stray / name).is_dir():
                return stray
    except OSError:
        return None
    return None


def hermes_home() -> Path:
    """Resolve ``HERMES_HOME`` with the documented precedence.

    Order: the env override (``LANGSTAGE_HERMES_HOME`` > ``HERMES_HOME`` > legacy
    ``DEEPAGENT_HERMES_HOME``, see :func:`hermes_home_override`) > existing
    ``~/.langstage-hermes`` > existing legacy ``~/.deepagent-hermes`` (so
    pre-rename installs keep their skills and memories) > default
    ``~/.langstage-hermes``. The result is not created — that's the caller's
    job (`tests/conftest.py::tmp_hermes_home` already does this).
    """
    override = hermes_home_override()
    if override:
        return Path(override)
    new_home = Path.home() / ".langstage-hermes"
    if new_home.is_dir():
        return new_home
    if LEGACY_HERMES_HOME.is_dir():
        return LEGACY_HERMES_HOME
    return new_home


def _hermes_global_toml_path(home: Path | None = None) -> Path:
    """The global Hermes config path: under ``home`` when given, else the env home."""
    return (home or hermes_home()) / "config.toml"


def _home_override_path(value: Any) -> Path:
    """An explicit ``hermes_home`` as an absolute path; raises ``ValueError`` if it isn't one (gh #285).

    Other malformed overrides fall back with a note. Falling back here would mean the
    shared env home, so one person's data would land in everyone's.
    """
    if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
        raise ValueError(f"hermes_home must be a directory path, got {value!r}")
    return Path(os.path.abspath(os.path.expanduser(value)))


def _find_hermes_project_toml(start: Path | None = None) -> Path | None:
    """Walk up from ``start`` (or cwd) looking for ``langstage-hermes.toml``
    (or the legacy ``deepagent-hermes.toml``; new name wins per directory)."""
    here = (start or Path.cwd()).resolve()
    for directory in (here, *here.parents):
        for fname in (HERMES_PROJECT_TOML, LEGACY_HERMES_PROJECT_TOML):
            candidate = directory / fname
            if candidate.is_file():
                return candidate
    return None


def _warn_legacy_hermes_toml(path: Path) -> None:
    """One-time deprecation notice when the legacy ``deepagent-hermes.toml`` is read.

    The legacy ``DEEPAGENT_HERMES_*`` env vars already warn, but the legacy project
    filename was honored silently, so a user whose config lives in it would get no
    migration signal before support is removed (gh #125). This is core's
    ``_warn_legacy_toml`` mechanism (same once-per-file dedupe set, same
    ``DeprecationWarning`` + one stderr ``note:``, same
    ``LANGSTAGE_SUPPRESS_LEGACY_NOTICE`` opt-out, silent under pytest), with the
    filename Hermes actually deprecates in the text instead of ``deepagents.toml``.
    """
    key = str(path)
    if key in _warned_legacy_toml:
        return
    _warned_legacy_toml.add(key)
    if _env_bool(os.getenv("LANGSTAGE_SUPPRESS_LEGACY_NOTICE")):
        return
    warnings.warn(
        f"{path} is deprecated; rename it to {HERMES_PROJECT_TOML}.",
        DeprecationWarning,
        stacklevel=2,
    )
    if "PYTEST_CURRENT_TEST" in os.environ:
        return
    print(
        f"note: config file {path} uses the legacy name; rename it to {HERMES_PROJECT_TOML}. "
        f"(Legacy {LEGACY_HERMES_PROJECT_TOML} support will be removed in a future release; "
        "set LANGSTAGE_SUPPRESS_LEGACY_NOTICE=1 to silence.)",
        file=sys.stderr,
    )


def _load_hermes_toml_layers(
    start: Path | None = None,
    home: Path | None = None,
) -> tuple[dict, list[Path], list[tuple[Path, dict]], list[tuple[Path, str]]]:
    """Load the global ``$HERMES_HOME/config.toml`` and project ``langstage-hermes.toml``.

    The Hermes-file twin of langstage-core's ``_load_toml_layers``, with the same return
    shape: ``(merged, sources, per_file, malformed)``. ``per_file`` keeps each parsed
    file's own dict in ascending precedence, so a value can be attributed to the file it
    actually came from (gh #55). ``malformed`` lists each file that exists but failed to
    parse, as ``(path, "<ExcType>: <message>")``, computed from THIS read. Core's
    ``describe()`` / ``config_dict()`` / ``config_issues()`` read it back, so
    ``--show-config`` says the file is MALFORMED instead of "no config found" (gh #151).
    """
    sources: list[Path] = []
    per_file: list[tuple[Path, dict]] = []
    malformed: list[tuple[Path, str]] = []
    merged: dict = {}
    candidates: list[Path] = []
    gpath = _hermes_global_toml_path(home)
    if gpath.is_file():
        candidates.append(gpath)
    ppath = _find_hermes_project_toml(start)
    if ppath is not None:
        candidates.append(ppath)
        if ppath.name == LEGACY_HERMES_PROJECT_TOML:
            _warn_legacy_hermes_toml(ppath)
    for path in candidates:
        data = _read_toml(path)
        # _read_toml catches the parse error, returns {} and records the path, so an
        # ignored file is never listed as read (gh #61) but IS reported as malformed.
        if str(path) in _malformed_toml:
            malformed.append((path, _malformed_toml_errors.get(str(path), "unparseable")))
            continue
        merged = _deep_merge(merged, data)
        sources.append(path)
        per_file.append((path, data))
    return merged, sources, per_file, malformed


def load_hermes_toml_config(start: Path | None = None) -> tuple[dict, list[Path]]:
    """Load + deep-merge the global and project ``langstage-hermes.toml`` files.

    Project wins on conflicts. Returns ``(merged_config, sources_used)``; a
    malformed file is skipped and not listed.
    """
    merged, sources, _, _ = _load_hermes_toml_layers(start)
    return merged, sources


def _toml_winner(parsed: list[tuple[Path, dict]], tkey: str) -> Path | None:
    """The highest-precedence parsed file that sets ``tkey`` (``None`` if none does)."""
    winner: Path | None = None
    for p, data in parsed:
        if _get_dotted(data, tkey) is not None:
            winner = p
    return winner


# ── Unknown-key detection (gh #84) ───────────────────────────────────
#
# A syntactically valid but unrecognized key in a hermes TOML is silently
# dropped — the CLI already warns on the two *other* ways config input can be
# wrong (a malformed file, a deprecated env var) but a mistyped key had no
# signal at all. The accepted key names are internally inconsistent
# (``memory.memory_enabled`` next to ``memory.nudge_interval``,
# ``model.aux_model`` for ``model_aux``), so a near-miss is the natural first
# guess. We diff each file's leaf keys against the resolver's OWN key map — so
# the recognized set can never drift from what actually resolves — and warn
# (never error, never change the exit code). ASCII-only for cp1252 consoles.

# Dedupe the note per (file, key) per process — resolve() runs many times per
# invocation and would otherwise repeat the same line.
_warned_unknown_toml_keys: set[str] = set()


def _field_is_dict(f: Any) -> bool:
    """True for a dataclass field whose value is a free-form dict.

    Such a field (e.g. ``skills_platform_disabled`` → ``skills.platform_disabled``)
    holds arbitrary user-chosen sub-keys (platform names), so its children are
    DATA, not config keys — we must never warn on them.
    """
    if f.default_factory is not MISSING:  # type: ignore[misc]
        try:
            return isinstance(f.default_factory(), dict)  # type: ignore[misc]
        except Exception:  # pragma: no cover - defensive
            return False
    return isinstance(getattr(f, "default", None), dict)


def _iter_unknown_leaf_keys(
    data: dict,
    recognized: set[str],
    containers: set[str],
    prefix: str = "",
) -> Any:
    """Yield the dotted path of every leaf key in ``data`` not in ``recognized``.

    Descends into nested tables (so a ``[section]`` header is never itself
    flagged — only its leaves are), but stops at a recognized key or a
    free-form container table (whose children are data, not keys).
    """
    for k, v in data.items():
        dotted = f"{prefix}.{k}" if prefix else k
        if dotted in recognized:
            continue  # a recognized field (incl. dict-valued ones) — don't descend
        if dotted in containers:
            continue  # free-form table (configurable, platform_disabled) — data below
        if isinstance(v, dict):
            yield from _iter_unknown_leaf_keys(v, recognized, containers, dotted)
        else:
            yield dotted


def _suggest_recognized_key(unknown_dotted: str, recognized: set[str]) -> str | None:
    """Nearest accepted key name for ``unknown_dotted`` (the "did you mean").

    Prefers a match within the same TOML section, and returns the accepted
    *leaf* name (``memory_enabled``, ``aux_model``) — what the user would write
    under the ``[section]`` header.
    """
    section = unknown_dotted.rsplit(".", 1)[0] if "." in unknown_dotted else ""
    leaf = unknown_dotted.rsplit(".", 1)[-1]
    same_section = [k for k in recognized if (k.rsplit(".", 1)[0] if "." in k else "") == section]
    pool = same_section or list(recognized)

    leaf_to_key: dict[str, str] = {}
    for k in pool:
        leaf_to_key.setdefault(k.rsplit(".", 1)[-1], k)
    matches = difflib.get_close_matches(leaf, list(leaf_to_key), n=1, cutoff=0.6)
    if matches:
        return matches[0]
    dotted_matches = difflib.get_close_matches(unknown_dotted, list(pool), n=1, cutoff=0.6)
    if dotted_matches:
        return dotted_matches[0].rsplit(".", 1)[-1]
    return None


# Keys SPEC §2 used to list that nothing ever read. They were removed in 0.5.26
# rather than left on `--show-config` looking like they work (gh #269); a file
# that still sets one is told so plainly instead of getting a "did you mean".
RETIRED_TOML_KEYS: frozenset[str] = frozenset(
    {
        "agent.api_max_retries",
        "agent.delegation_max_iterations",
        "agent.task_completion_guidance",
        "agent.environment_probe",
        "agent.tool_use_enforcement",
        "delegation.max_concurrent_children",
        "delegation.max_spawn_depth",
        "delegation.max_iterations",
        "curator.prune_builtins",
    }
)


def _format_unknown_key_note(path: Path, dotted: str, suggestion: str | None) -> str:
    """One ASCII-only ``note:`` line naming the dropped key (+ optional hint)."""
    if "." in dotted:
        section, leaf = dotted.rsplit(".", 1)
        shown = f"[{section}] {leaf}"
    else:
        shown = dotted
    if dotted in RETIRED_TOML_KEYS:
        return f"note: config key '{shown}' in {path.name} has no effect in langstage-hermes (ignored)."
    note = f"note: unknown config key '{shown}' in {path.name} (ignored)."
    if suggestion:
        note += f" Did you mean '{suggestion}'?"
    return note


def hermes_unknown_toml_keys(
    parsed: list[tuple[Path, dict]],
    recognized: set[str] | None = None,
    containers: set[str] | None = None,
) -> list[tuple[Path, str, str | None]]:
    """``(path, dotted_key, suggestion)`` for every unrecognized key.

    Pure (no I/O) so it is directly testable. ``recognized`` / ``containers``
    default to :class:`HermesConfig`'s own maps, built from the same
    ``field -> toml-key`` mapping ``--show-config`` prints (gh #84).
    """
    if recognized is None:
        recognized = HermesConfig._recognized_toml_keys()
    if containers is None:
        containers = HermesConfig._toml_container_keys()
    out: list[tuple[Path, str, str | None]] = []
    for path, data in parsed:
        if not isinstance(data, dict):  # pragma: no cover - defensive
            continue
        for dotted in _iter_unknown_leaf_keys(data, recognized, containers):
            hint = None if dotted in RETIRED_TOML_KEYS else _suggest_recognized_key(dotted, recognized)
            out.append((path, dotted, hint))
    return out


def _warn_unknown_hermes_keys(parsed: list[tuple[Path, dict]]) -> None:
    """Emit one deduped stderr ``note:`` per unrecognized hermes-TOML key.

    Warning only — never raises, never changes the exit code (a config file
    that suddenly fails to load would be a far worse regression than a dropped
    key). Suppressed under pytest (keeps suites clean, like the base config's
    legacy/malformed notices) and via ``LANGSTAGE_SUPPRESS_UNKNOWN_KEY_NOTICE``.
    """
    if "PYTEST_CURRENT_TEST" in os.environ:
        return
    if _env_bool(os.getenv("LANGSTAGE_SUPPRESS_UNKNOWN_KEY_NOTICE")):
        return
    for path, dotted, suggestion in hermes_unknown_toml_keys(parsed):
        dedupe_key = f"{path}::{dotted}"
        if dedupe_key in _warned_unknown_toml_keys:
            continue
        _warned_unknown_toml_keys.add(dedupe_key)
        print(_format_unknown_key_note(path, dotted, suggestion), file=sys.stderr)


# ── Field casters ────────────────────────────────────────────────────


def _env_list_csv(value: str | None, default: list[str] | None = None) -> list[str]:
    """Parse a comma-separated env string into ``list[str]``; empty → ``[]``."""
    if value is None or value == "":
        return list(default or [])
    return [item.strip() for item in value.split(",") if item.strip()]


def _as_str_list(value: Any, what: str) -> list[str]:
    """A TOML/override value for a ``list[str]`` field, as a list of strings.

    A bare string is read like the env layer reads it (``_env_list_csv``): split on
    commas, so ``disabled_toolsets = "file"`` means ``["file"]`` in TOML exactly as
    ``LANGSTAGE_HERMES_AGENT_DISABLED_TOOLSETS=file`` already did. It used to pass
    through verbatim, so the runtime iterated the characters (``['f','i','l','e']``)
    or crashed on a ``Path`` (gh #209). Any other non-list, or a list holding a
    non-string, raises ``TypeError`` so ``resolve()`` keeps the layer beneath with a
    note and a ``config_issues()`` entry.
    """
    if isinstance(value, str):
        return _env_list_csv(value)
    if isinstance(value, (list, tuple)):
        bad = [v for v in value if not isinstance(v, str)]
        if bad:
            raise TypeError(f"expected a list of strings for {what}, got item {bad[0]!r}")
        return list(value)
    raise TypeError(f"expected a list of strings for {what}, got {type(value).__name__} {value!r}")


def _coerce_field(f: Any, value: Any) -> Any:
    """``_coerce`` plus the container shapes only hermes declares (gh #209).

    Core's ``_coerce`` handles Path, bool, numeric and text fields and returns any
    other shape unchanged, so the five ``list[str]`` fields and the
    ``dict[str, list[str]]`` ``skills_platform_disabled`` were never checked.
    """
    ftype = str(f.type)
    if ftype == "list[str]":
        return _as_str_list(value, f.name)
    if ftype == "dict[str, list[str]]":
        if not isinstance(value, dict):
            raise TypeError(f"expected a table of lists for {f.name}, got {type(value).__name__} {value!r}")
        return {str(k): _as_str_list(v, f"{f.name}.{k}") for k, v in value.items()}
    return _coerce(f, value)


def _env_float(value: str | None) -> float:
    return float(value) if value not in (None, "") else 0.0


# ── HermesConfig ─────────────────────────────────────────────────────


@dataclass
class HermesConfig(HostConfig):
    """Full ``langstage-hermes`` runtime config.

    Inherits the shared ``DEEPAGENT_*`` core (agent_spec, workspace_root,
    host, port, debug, title) from ``HostConfig``. Adds every Hermes-specific
    knob from SPEC §2, env-bound under ``DEEPAGENT_HERMES_*``.
    """

    # ── [model] ──
    model_default: str = "anthropic:claude-sonnet-4-6"
    model_provider: str = "auto"
    model_context_length: int | None = None
    model_max_tokens: int | None = None
    model_aux: str = "anthropic:claude-haiku-4-5-20251001"

    # ── [agent] ──
    agent_max_iterations: int = 90
    agent_disabled_toolsets: list[str] = field(default_factory=list)

    # ── [memory] ──
    memory_enabled: bool = True
    memory_user_profile_enabled: bool = True
    memory_nudge_interval: int = 10
    memory_char_limit: int = 2200
    memory_user_char_limit: int = 1375
    memory_provider: str = ""

    # ── [skills] ──
    skills_creation_nudge_interval: int = 10
    skills_external_dirs: list[str] = field(default_factory=list)
    skills_disabled: list[str] = field(default_factory=list)
    skills_platform_disabled: dict[str, list[str]] = field(default_factory=dict)

    # ── [compression] ──
    compression_enabled: bool = True
    compression_threshold: float = 0.50
    compression_target_ratio: float = 0.20
    compression_protect_first_n: int = 3
    compression_protect_last_n: int = 20
    compression_abort_on_summary_failure: bool = False

    # ── [curator] ──
    curator_enabled: bool = True
    curator_interval_hours: int = 168
    curator_min_idle_hours: int = 2
    curator_stale_after_days: int = 30
    curator_archive_after_days: int = 90

    # ── [cron] ──
    cron_tick_seconds: int = 60
    # Bind the `cronjob` tool so the agent can manage scheduled jobs from a chat.
    # Off by default; `create` / `resume` / `run-now` always pause for approval.
    cron_agent_tool: bool = False

    # ── [plugins] ──
    plugins_enabled: list[str] = field(default_factory=list)
    plugins_disabled: list[str] = field(default_factory=list)

    # ── env mapping (additive: base ``DEEPAGENT_*`` core still resolves) ──
    _ENV: ClassVar[dict[str, tuple[str, Callable[[str], Any]]]] = {
        # [model]
        "model_default": ("DEEPAGENT_HERMES_MODEL_DEFAULT", str),
        "model_provider": ("DEEPAGENT_HERMES_MODEL_PROVIDER", str),
        "model_context_length": ("DEEPAGENT_HERMES_MODEL_CONTEXT_LENGTH", int),
        "model_max_tokens": ("DEEPAGENT_HERMES_MODEL_MAX_TOKENS", int),
        "model_aux": ("DEEPAGENT_HERMES_MODEL_AUX", str),
        # [agent]
        "agent_max_iterations": ("DEEPAGENT_HERMES_AGENT_MAX_ITERATIONS", int),
        "agent_disabled_toolsets": (
            "DEEPAGENT_HERMES_AGENT_DISABLED_TOOLSETS",
            _env_list_csv,
        ),
        # [memory]
        "memory_enabled": ("DEEPAGENT_HERMES_MEMORY_ENABLED", _env_bool_strict),
        "memory_user_profile_enabled": (
            "DEEPAGENT_HERMES_MEMORY_USER_PROFILE_ENABLED",
            _env_bool_strict,
        ),
        "memory_nudge_interval": ("DEEPAGENT_HERMES_MEMORY_NUDGE_INTERVAL", int),
        "memory_char_limit": ("DEEPAGENT_HERMES_MEMORY_CHAR_LIMIT", int),
        "memory_user_char_limit": ("DEEPAGENT_HERMES_MEMORY_USER_CHAR_LIMIT", int),
        "memory_provider": ("DEEPAGENT_HERMES_MEMORY_PROVIDER", str),
        # [skills]
        "skills_creation_nudge_interval": (
            "DEEPAGENT_HERMES_SKILLS_CREATION_NUDGE_INTERVAL",
            int,
        ),
        "skills_external_dirs": ("DEEPAGENT_HERMES_SKILLS_EXTERNAL_DIRS", _env_list_csv),
        "skills_disabled": ("DEEPAGENT_HERMES_SKILLS_DISABLED", _env_list_csv),
        # [compression]
        "compression_enabled": ("DEEPAGENT_HERMES_COMPRESSION_ENABLED", _env_bool_strict),
        "compression_threshold": ("DEEPAGENT_HERMES_COMPRESSION_THRESHOLD", _env_float),
        "compression_target_ratio": (
            "DEEPAGENT_HERMES_COMPRESSION_TARGET_RATIO",
            _env_float,
        ),
        "compression_protect_first_n": (
            "DEEPAGENT_HERMES_COMPRESSION_PROTECT_FIRST_N",
            int,
        ),
        "compression_protect_last_n": (
            "DEEPAGENT_HERMES_COMPRESSION_PROTECT_LAST_N",
            int,
        ),
        "compression_abort_on_summary_failure": (
            "DEEPAGENT_HERMES_COMPRESSION_ABORT_ON_SUMMARY_FAILURE",
            _env_bool_strict,
        ),
        # [curator]
        "curator_enabled": ("DEEPAGENT_HERMES_CURATOR_ENABLED", _env_bool_strict),
        "curator_interval_hours": ("DEEPAGENT_HERMES_CURATOR_INTERVAL_HOURS", int),
        "curator_min_idle_hours": ("DEEPAGENT_HERMES_CURATOR_MIN_IDLE_HOURS", int),
        "curator_stale_after_days": ("DEEPAGENT_HERMES_CURATOR_STALE_AFTER_DAYS", int),
        "curator_archive_after_days": (
            "DEEPAGENT_HERMES_CURATOR_ARCHIVE_AFTER_DAYS",
            int,
        ),
        # [cron]
        "cron_tick_seconds": ("DEEPAGENT_HERMES_CRON_TICK_SECONDS", int),
        "cron_agent_tool": ("DEEPAGENT_HERMES_CRON_AGENT_TOOL", _env_bool_strict),
        # [plugins]
        "plugins_enabled": ("DEEPAGENT_HERMES_PLUGINS_ENABLED", _env_list_csv),
        "plugins_disabled": ("DEEPAGENT_HERMES_PLUGINS_DISABLED", _env_list_csv),
    }

    # ── TOML key map (dotted path within langstage-hermes.toml) ──
    _TOML: ClassVar[dict[str, str]] = {
        # [model]
        "model_default": "model.default",
        "model_provider": "model.provider",
        "model_context_length": "model.context_length",
        "model_max_tokens": "model.max_tokens",
        "model_aux": "model.aux_model",
        # [agent]
        "agent_max_iterations": "agent.max_iterations",
        "agent_disabled_toolsets": "agent.disabled_toolsets",
        # [memory]
        "memory_enabled": "memory.memory_enabled",
        "memory_user_profile_enabled": "memory.user_profile_enabled",
        "memory_nudge_interval": "memory.nudge_interval",
        "memory_char_limit": "memory.memory_char_limit",
        "memory_user_char_limit": "memory.user_char_limit",
        "memory_provider": "memory.provider",
        # [skills]
        "skills_creation_nudge_interval": "skills.creation_nudge_interval",
        "skills_external_dirs": "skills.external_dirs",
        "skills_disabled": "skills.disabled",
        "skills_platform_disabled": "skills.platform_disabled",
        # [compression]
        "compression_enabled": "compression.enabled",
        "compression_threshold": "compression.threshold",
        "compression_target_ratio": "compression.target_ratio",
        "compression_protect_first_n": "compression.protect_first_n",
        "compression_protect_last_n": "compression.protect_last_n",
        "compression_abort_on_summary_failure": "compression.abort_on_summary_failure",
        # [curator]
        "curator_enabled": "curator.enabled",
        "curator_interval_hours": "curator.interval_hours",
        "curator_min_idle_hours": "curator.min_idle_hours",
        "curator_stale_after_days": "curator.stale_after_days",
        "curator_archive_after_days": "curator.archive_after_days",
        # [cron]
        "cron_tick_seconds": "cron.tick_seconds",
        "cron_agent_tool": "cron.agent_tool",
        # [plugins]
        "plugins_enabled": "plugins.enabled",
        "plugins_disabled": "plugins.disabled",
    }

    # field -> path kind for values that name files/directories. Merged with core's
    # map (agent_spec: "spec", workspace_root: "path") across the MRO. A relative path
    # from a TOML file resolves against THAT FILE's directory, like core 1.0.36; env /
    # override values stay cwd-relative; ``~`` is expanded from every source. A list
    # field (skills.external_dirs) normalizes each entry. (gh #162)
    _TOML_PATHS: ClassVar[dict[str, str]] = {
        "skills_external_dirs": "path",
    }

    # ── home ──

    # The home this config was given in code, or None to read the environment on each
    # use (gh #285). An InitVar, not a field: `fields()` (so --show-config, TOML and env
    # resolution) doesn't see it, but `dataclasses.replace()` still carries it over.
    home_override: InitVar[Path | str | None] = None

    def __post_init__(self, home_override: Path | str | None) -> None:
        self.home_override = None if home_override is None else _home_override_path(home_override)

    @property
    def hermes_home(self) -> Path:
        """The home everything built from this config reads and writes.

        ``resolve(overrides={"hermes_home": ...})`` if given, else the environment, read
        now with the same precedence as the module helper.
        """
        return self.home_override or hermes_home()

    def skills_filter_config(self) -> dict[str, Any]:
        """Shape the disabled-skill knobs for ``SkillLibrary(config=...)``.

        ``SkillLibrary.list()`` filters ``config["disabled"]`` /
        ``config["platform_disabled"]`` (SPEC §10), but the filter is dead code
        unless a caller threads this dict in. Every production construction site
        (agent runtime, ``skills list``, the ``skills_list`` tool) must pass it
        or ``skills.disabled`` / ``skills.platform_disabled`` are silent no-ops
        (gh #74).
        """
        return {
            "disabled": self.skills_disabled,
            "platform_disabled": self.skills_platform_disabled,
        }

    # ── recognized-key introspection (gh #84) ──

    @classmethod
    def _recognized_toml_keys(cls) -> set[str]:
        """Every dotted TOML key the resolver accepts.

        Built from the live ``field -> toml-key`` map (base ``HostConfig`` keys
        like ``agent.spec`` + every Hermes key), so the unknown-key check can
        never drift from what ``--show-config`` prints / what actually resolves.
        """
        return set(cls._toml_map().values())

    @classmethod
    def _toml_container_keys(cls) -> set[str]:
        """Dotted keys whose value is a free-form table (children are data).

        Covers dict-valued fields (e.g. ``skills.platform_disabled``, keyed by
        arbitrary platform names) plus the ``configurable`` passthrough table
        forwarded to the graph — none of whose sub-keys are config keys, so we
        must not warn on them.
        """
        tmap = cls._toml_map()
        containers = {"configurable"}
        for f in fields(cls):
            tkey = tmap.get(f.name)
            if tkey is not None and _field_is_dict(f):
                containers.add(tkey)
        return containers

    # ── resolution ──

    @classmethod
    def resolve(  # type: ignore[override]
        cls,
        *,
        overrides: dict[str, Any] | None = None,
        toml_start: Path | None = None,
        env: dict[str, str] | None = None,
        use_toml: bool = True,
    ) -> HermesConfig:
        """Resolve through ``defaults < TOML < env < overrides``.

        Layers (lowest precedence first):
          1. Dataclass defaults (SPEC §2 verbatim)
          2. ``deepagents.toml`` (cross-host shared keys only — base behavior)
          3. ``$HERMES_HOME/config.toml`` (default ``~/.langstage-hermes/config.toml``;
             moves with a custom ``HERMES_HOME``) then ``./langstage-hermes.toml``
          4. ``LANGSTAGE_*`` (core) and ``LANGSTAGE_HERMES_*`` (this class) env
             vars — the legacy ``DEEPAGENT_*`` spellings still resolve as a
             fallback (canonical wins) and warn.
          5. Explicit ``overrides`` keyword

        ``overrides={"hermes_home": path}`` sets the home for this config alone, without
        touching the environment: layer 3 reads that home's ``config.toml``, and an
        agent or middleware built from the config keeps everything there. An empty or
        non-path value raises ``ValueError`` (gh #285).

        ``use_toml=False`` skips both TOML layers.
        """
        overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
        home = _home_override_path(overrides["hermes_home"]) if "hermes_home" in overrides else None
        env = os.environ if env is None else env

        # Layer 2: cross-host TOML (langstage.toml / deepagents.toml), through core's
        # loader. Layer 3: the hermes files, through its twin. Both return the per-file
        # dicts (so a field's source names the file it actually came from, gh #55) and
        # the found-but-malformed files (so --show-config can say so, gh #151).
        empty: tuple = ({}, [], [], [])
        base_toml_data, base_toml_paths, base_toml_parsed, base_malformed = _load_toml_layers(toml_start) if use_toml else empty
        hermes_toml_data, hermes_toml_paths, hermes_toml_parsed, hermes_malformed = (
            _load_hermes_toml_layers(toml_start, home) if use_toml else empty
        )
        # Every value this resolve had to drop, as data for core's config_issues().
        value_issues: list[dict] = []

        env_map = cls._env_map()
        toml_map = cls._toml_map()
        path_kinds = cls._toml_paths_map()

        values: dict[str, Any] = {}
        sources: dict[str, str] = {}
        toml_dirs: dict[str, Path] = {}
        for f in fields(cls):
            name = f.name
            # default
            if f.default is not MISSING:
                val: Any = f.default
            elif f.default_factory is not MISSING:  # type: ignore[misc]
                val = f.default_factory()  # type: ignore[misc]
            else:
                val = None
            src = "default"
            toml_dir: Path | None = None

            tkey = toml_map.get(name)
            if tkey is not None:
                # Coerce each file on its own, lowest precedence first: the base stack
                # (global ~/.langstage/config.toml, then the project langstage.toml),
                # then the hermes stack ($HERMES_HOME/config.toml, then the project
                # langstage-hermes.toml). A value that can't be coerced keeps whatever
                # the layer beneath resolved, so a typo in a project file falls back to
                # the global value one layer down, not to the default (the hermes twin
                # of langstage-core #207). It must degrade, never crash the command
                # that loads config (gh #122). Each accepted value is attributed to the
                # file that supplied it (gh #55), and a relative path is rebased onto
                # that file's directory (gh #162). A table-valued key keeps each
                # stack's deep-merged view, so global and project entries still combine.
                for merged, parsed in (
                    (base_toml_data, base_toml_parsed),
                    (hermes_toml_data, hermes_toml_parsed),
                ):
                    layers = parsed
                    if isinstance(_get_dotted(merged, tkey), dict):
                        winner = _toml_winner(parsed, tkey)
                        layers = [(winner, merged)] if winner is not None else []
                    for tpath, tdata in layers:
                        tv = _get_dotted(tdata, tkey)
                        if tv is None:
                            continue
                        try:
                            coerced = _coerce_field(f, tv)
                        except (ValueError, TypeError) as exc:
                            # Same one-line note as core, via the shared helper, so the
                            # wording can't drift.
                            _warn_malformed_toml_value(tkey, tv, exc, val, [tpath], kept_src=src)
                            value_issues.append(_value_issue("malformed_value", name, f"toml:{tkey}", tv, exc, val))
                            continue
                        val = coerced
                        src = f"toml ({tpath.name})"
                        toml_dir = tpath.parent

            if name in env_map:
                var, caster = env_map[name]
                # Normalize to (canonical LANGSTAGE_*, legacy DEEPAGENT_*) and
                # check canonical first, falling back to legacy with a warning —
                # identical to the base HostConfig.resolve(). The override used to
                # read only the raw declared name, so the canonical names this
                # class advertises (and describe() prints) were silently dead
                # while only the legacy spelling worked (gh #24).
                canonical, legacy = _env_pair(var)
                ev = env.get(canonical)
                used = canonical
                if ev is None or ev == "":
                    ev = env.get(legacy)
                    used = legacy
                    if ev not in (None, "") and legacy != canonical:
                        _warn_legacy_env(legacy, canonical)
                if ev is not None and ev != "":
                    try:
                        val = caster(ev)
                        src = f"env:{used}"
                    except (ValueError, TypeError) as exc:
                        # A malformed numeric LANGSTAGE_HERMES_* env var used to raise
                        # an uncaught ValueError out of resolve() and crash --show-config,
                        # verify, skills list, curator, plugins — the very commands the
                        # README says to run first (gh #83). Degrade like the base
                        # HostConfig.resolve() now does (langstage-core #104): keep the
                        # value resolved so far (a TOML value if one is set, else the
                        # default), leave its source intact, and emit the same one-line
                        # note. Same core helper so the wording can't drift.
                        _warn_malformed_env_value(used, ev, exc, val, src)
                        value_issues.append(_value_issue("malformed_value", name, f"env:{used}", ev, exc, val))

            if name in overrides:
                # Overrides go through the same coercion as TOML (the hermes twin of
                # langstage-core #225): overrides={"memory_nudge_interval": "5"} used to
                # stay the str '5', and a bool "false" stayed truthy. An uncoercible
                # value keeps the layer beneath, with a note and a config_issues() entry.
                ov = overrides[name]
                try:
                    coerced = _coerce_field(f, ov)
                except (ValueError, TypeError) as exc:
                    _warn_malformed_override(name, ov, exc, val, src)
                    value_issues.append(_value_issue("malformed_value", name, "override", ov, exc, val))
                else:
                    val = coerced
                    src = "override"

            # Path-valued fields follow core's rule (gh #162): a relative path from a
            # TOML file resolves against that file's directory, not the cwd, so running
            # from another directory can't silently point somewhere else.
            kind = path_kinds.get(name)
            if kind is not None and val is not None:
                base = toml_dir if src.startswith("toml") else None
                if isinstance(val, list):
                    # Keep list[str] (it is printed / JSON-dumped as-is).
                    val = [str(_normalize_path_value(kind, v, base)) for v in val]
                else:
                    val = _normalize_path_value(kind, val, base)
                if base is not None:
                    toml_dirs[name] = base

            values[name] = val
            sources[name] = src

        obj = cls(**values, home_override=home)
        obj._sources = sources  # type: ignore[attr-defined]
        obj._toml_paths = base_toml_paths + hermes_toml_paths  # type: ignore[attr-defined]
        # The attributes core's describe() / config_dict() / malformed_toml() /
        # config_issues() read, so a present-but-malformed file is reported as MALFORMED,
        # not "no config found" (gh #151).
        obj._toml_files = base_toml_parsed + hermes_toml_parsed  # type: ignore[attr-defined]
        obj._hermes_toml_files = hermes_toml_parsed  # type: ignore[attr-defined]  # unknown_toml_keys() (gh #170)
        obj._toml_malformed = base_malformed + hermes_malformed  # type: ignore[attr-defined]
        obj._value_issues = value_issues  # type: ignore[attr-defined]
        obj._toml_dirs = toml_dirs  # type: ignore[attr-defined]  # for toml_dir_for() (gh #162)
        # Warn (never fail) on unrecognized keys in the hermes TOML files — the
        # last silent config-failure path. Uses the already-parsed per-file dicts,
        # so it costs a dict walk, not a re-read, and covers BOTH the global
        # $HERMES_HOME/config.toml and the project langstage-hermes.toml (gh #84).
        if use_toml:
            _warn_unknown_hermes_keys(hermes_toml_parsed)
        return obj

    def unknown_toml_keys(self) -> list[str]:
        """Unrecognized keys in the hermes TOML files, from the same detector as the
        stderr ``note:`` lines (gh #84).

        Core's version reads ``_toml_data``, which this resolver never sets, so
        ``--show-config --json`` reported ``toml.unknown_keys: []`` and no issues while
        the human CLI warned about the same typos (gh #170). The shared
        ``langstage.toml`` isn't linted here: it carries the other stages' keys.
        """
        found = hermes_unknown_toml_keys(getattr(self, "_hermes_toml_files", []))
        return sorted({dotted for _path, dotted, _hint in found})

    def config_issues(self) -> list[dict]:
        """Core's issues, with hermes' typo suggestion as ``did_you_mean`` (gh #170)."""
        issues = super().config_issues()
        hints = {dotted: hint for _path, dotted, hint in hermes_unknown_toml_keys(getattr(self, "_hermes_toml_files", []))}
        for issue in issues:
            if issue.get("kind") != "unknown_toml_key" or issue.get("did_you_mean"):
                continue
            hint = hints.get(issue.get("key"))
            if hint:
                issue["did_you_mean"] = hint
                issue["message"] += f" (did you mean '{hint}'?)"
        return issues

    def describe(self, omit_keys: list[str] | None = None, configurable: dict | None = None) -> str:
        """Like the base dump, but the 'no TOML found' line lists the search
        order Hermes actually uses — leading with the documented
        ``langstage-hermes.toml`` (the base message only named the cross-host
        ``langstage.toml``/``deepagents.toml``). (gh #-dogfood)

        The global path is shown as the *resolved* ``$HERMES_HOME/config.toml`` —
        NOT a hardcoded ``~/.langstage-hermes/config.toml`` — because the global
        config lives under ``HERMES_HOME`` and moves with it. Printing the fixed
        default misdirected anyone who set a custom ``HERMES_HOME`` to the wrong
        path (gh #57).

        ``omit_keys`` / ``configurable`` are forwarded to the base renderer so this
        override doesn't silently drop them — the whole diagnostic still comes from the
        single ``HostConfig.describe`` (config-diagnostic consolidation).
        """
        text = super().describe(omit_keys=omit_keys, configurable=configurable)
        global_toml = _hermes_global_toml_path(self.home_override)
        # Build the "looked for" list from the SAME constants the resolver iterates
        # (_find_hermes_project_toml searches HERMES_PROJECT_TOML then the legacy
        # LEGACY_HERMES_PROJECT_TOML per directory), so the diagnostic can never claim
        # a narrower search than what actually runs. The legacy `deepagent-hermes.toml`
        # IS still read and honored (per the CHANGELOG), so it must be listed — omitting
        # it sent a migrating user chasing a non-problem (gh #64, follow-up to #57).
        looked_for = ", ".join(
            [
                f"./{HERMES_PROJECT_TOML}",
                f"./{LEGACY_HERMES_PROJECT_TOML}",
                str(global_toml),
                "./langstage.toml",
                "./deepagents.toml",
            ]
        )
        return text.replace(
            "TOML: no langstage.toml (or legacy deepagents.toml) found",
            f"TOML: no config found (looked for {looked_for})",
        )


__all__ = [
    "HERMES_GLOBAL_TOML",
    "HERMES_PROJECT_TOML",
    "HermesConfig",
    "hermes_home",
    "hermes_home_override",
    "hermes_unknown_toml_keys",
    "load_hermes_toml_config",
]
