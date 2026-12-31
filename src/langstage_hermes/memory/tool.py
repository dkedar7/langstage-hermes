"""``MemoryToolMiddleware`` + the single ``memory`` tool (SPEC §13.1).

Frozen-snapshot pattern — the load-bearing invariant
----------------------------------------------------

At ``before_agent`` time we read ``$HERMES_HOME/memories/MEMORY.md`` and
``USER.md`` from disk, scan every entry for prompt-injection content, and
store the result as ``state["memory_snapshot"]`` and ``state["user_snapshot"]``.

The ``memory`` tool writes mutations to disk immediately (durable across
sessions and processes) but **does not** mutate the snapshot fields. The
volatile system-prompt layer reads only from the snapshot fields, so the
system prompt stays byte-identical for the entire session — which is the
whole point: the Anthropic / OpenAI prefix caches hit every turn.

The snapshot refreshes implicitly at the next session start.

Threat-pattern scanning
-----------------------

Each entry is scanned with ``threat_patterns.scan(entry, scope="memory")``
at snapshot-build time. On a hit, the snapshot contains
``"[BLOCKED: <reason>]"`` instead of the raw entry; the live disk file
keeps the raw text so the user can ``memory(action="read", ...)`` to see
the poisoned entry and ``memory(action="remove", index=N)`` to delete it.
Silently dropping would hide the attack.

Entry delimiter is ``\\n§\\n`` (section sign), mirroring Hermes verbatim.

Tool surface
------------

```
memory(
    action: Literal["add", "replace", "remove", "read"],
    target: Literal["memory", "user"],
    entry: str = "",
    index: int | None = None,
) -> str
```

- ``add``: append ``entry``; reject if the new total exceeds the char limit.
- ``replace``: overwrite the entry at ``index`` with ``entry``.
- ``remove``: drop the entry at ``index``.
- ``read``: return the **live** disk contents (not the snapshot) so the user
  can see what's actually there, including anything the snapshot blocked.

Audit log
---------

Every ``add`` / ``replace`` / ``remove`` that changes the file appends a row to
the audit log in ``<HERMES_HOME>/state.db`` (see ``memory/audit.py``): the layer
before and after, the source (``agent``, or ``review`` for the reflection fork)
and the run's ``session_id``. ``langstage-hermes audit log`` lists them and
``audit rollback memory:<target> <id>`` undoes one. Recording is best-effort and
never fails the write; it does not touch the snapshot.

Turning a layer off (gh #228)
-----------------------------

``memory.memory_enabled = false`` turns MEMORY.md off and
``memory.user_profile_enabled = false`` turns USER.md off. An off layer is not
read into the snapshot, and the ``memory`` tool refuses every action on it
(``read`` too) without touching the file; existing files stay on disk as they
are. With both off the middleware binds no tool at all. ``enabled_targets``
maps a ``HermesConfig`` to the layers that are on.

Char limits (defaults match SPEC §2): ``memory_char_limit=2200`` for MEMORY.md,
``user_char_limit=1375`` for USER.md. Limits apply to the joined byte length
of all entries — exceeding them returns a helpful error instead of silently
truncating.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import WithJsonSchema

from langstage_hermes.memory import audit as memory_audit
from langstage_hermes.memory import threat_patterns

logger = logging.getLogger(__name__)

# Entry separator — matches Hermes exactly. Tests pin this value.
ENTRY_DELIMITER = "\n§\n"

# Default char limits — SPEC §2 / Hermes defaults. Overridable per-instance.
DEFAULT_MEMORY_CHAR_LIMIT = 2200
DEFAULT_USER_CHAR_LIMIT = 1375

Target = Literal["memory", "user"]
Action = Literal["add", "replace", "remove", "read"]

# Which config flag turns each layer off (gh #228), for the refusal message.
_TARGET_SWITCH: dict[str, tuple[str, str]] = {
    "memory": ("MEMORY.md", "memory.memory_enabled"),
    "user": ("USER.md", "memory.user_profile_enabled"),
}


def enabled_targets(cfg: Any) -> tuple[Target, ...]:
    """The memory layers a resolved ``HermesConfig`` leaves on (gh #228).

    ``memory.memory_enabled`` gates MEMORY.md (``"memory"``) and
    ``memory.user_profile_enabled`` gates USER.md (``"user"``). An empty tuple
    means the ``memory`` toolset is off as a whole.
    """
    out: list[Target] = []
    if getattr(cfg, "memory_enabled", True):
        out.append("memory")
    if getattr(cfg, "memory_user_profile_enabled", True):
        out.append("user")
    return tuple(out)


def _disabled_message(target: str) -> str:
    filename, key = _TARGET_SWITCH[target]
    layer = "user profile" if target == "user" else "memory"
    return (
        f"The {layer} layer ({filename}) is turned off ({key} = false), so target={target!r} "
        f"can't be read or written. Nothing was changed."
    )


# What to say when exactly one layer is on (gh #228): the prompts that steer what
# gets saved (the agent's memory guidance, the review fork's prompts) must not
# send the off layer's kind of fact into the layer that is still on.
_USER_OFF_NOTE = (
    "The user profile (USER.md) is turned off (memory.user_profile_enabled = false), so only your own "
    "notes are kept: save with target='memory' only. Do not save personal facts about the user (name, "
    "preferences, role, communication style, how they want you to work) anywhere, including under 'memory'."
)
_MEMORY_OFF_NOTE = (
    "Your own notes (MEMORY.md) are turned off (memory.memory_enabled = false), so only the user profile "
    "is kept: save with target='user' only. Do not put environment details, conventions or tool quirks "
    "in the user profile."
)


def layer_note(targets: tuple[str, ...] | list[str]) -> str:
    """The note for prompts when exactly one memory layer is on, else ``""`` (gh #228).

    It names the layer that is on, the target to use, and the kind of fact that
    must not move into it now that its own layer is off.
    """
    on = set(targets)
    if on == {"memory"}:
        return _USER_OFF_NOTE
    if on == {"user"}:
        return _MEMORY_OFF_NOTE
    return ""


# ── State schema ─────────────────────────────────────────────────────


class MemoryStateExt(AgentState):
    """State fields owned by ``MemoryToolMiddleware``.

    These fields are also declared on the global ``HermesState`` (in
    ``langstage_hermes/state.py``, owned by another agent). Declaring them
    here makes the middleware testable in isolation; ``langchain.agents``
    merges the schemas so duplicate-declared fields collapse to a single
    column at compile time.

    - ``memory_snapshot`` / ``user_snapshot``: frozen at ``before_agent``;
      consumed by the volatile-layer prompt builder. Never mutated by the
      ``memory`` tool — that's the invariant the prefix cache depends on.
    - ``turns_since_memory``: reset to 0 on every ``memory`` tool call so
      the reflection middleware can decide when to nudge.
    - ``memory_snapshot_loaded``: set once the snapshot is frozen for this
      thread. The snapshot keys can't say that themselves: a reducer channel on
      a ``str`` field starts out as ``""``, so in a compiled graph both keys are
      always present and the old "already loaded" check skipped the load on
      every run. The memory and user profile never reached the prompt.
    """

    memory_snapshot: NotRequired[Annotated[str, lambda _a, b: b]]
    user_snapshot: NotRequired[Annotated[str, lambda _a, b: b]]
    memory_snapshot_loaded: NotRequired[Annotated[bool, lambda _a, b: b]]
    turns_since_memory: NotRequired[Annotated[int, lambda _a, b: b]]


# ── Disk helpers ─────────────────────────────────────────────────────


def _hermes_home() -> Path:
    """Resolve ``HERMES_HOME`` from env. Tests use the ``tmp_hermes_home`` fixture.

    Delegates to ``config.hermes_home`` (``LANGSTAGE_HERMES_HOME`` →
    ``HERMES_HOME`` → legacy ``DEEPAGENT_HERMES_HOME`` → ``~/.langstage-hermes``).
    """
    from langstage_hermes.config import hermes_home

    return hermes_home()


def _memory_dir(home: Path | None = None) -> Path:
    """Profile-scoped memory directory. Resolved per-call so HERMES_HOME swaps stick.

    ``home`` is the config's own home (gh #285); ``None`` reads the environment.

    Caching this at import time would break the ``tmp_hermes_home`` fixture
    (and real-world profile switches), so we re-resolve every call. Cheap.
    """
    return (home or _hermes_home()) / "memories"


def _file_for(target: Target, home: Path | None = None) -> Path:
    return _memory_dir(home) / ("USER.md" if target == "user" else "MEMORY.md")


def _read_entries(path: Path) -> list[str]:
    """Read a memory file and split on the section delimiter.

    Returns ``[]`` on missing/empty file or any I/O error — callers should
    not see exceptions from a malformed disk file.
    """
    if not path.exists():
        return []
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as e:
        logger.warning("Failed to read %s: %s", path, e)
        return []
    if not raw.strip():
        return []
    entries = [e.strip() for e in raw.split(ENTRY_DELIMITER)]
    return [e for e in entries if e]


def _write_entries_atomic(path: Path, entries: list[str]) -> None:
    """Persist ``entries`` to ``path`` via temp-file + rename.

    Atomic rename avoids the read/empty-window race that ``open("w")`` would
    create — concurrent readers see either the old complete file or the new
    one, never an empty truncated file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    content = ENTRY_DELIMITER.join(entries)
    fd, tmp_path_str = tempfile.mkstemp(dir=str(path.parent), prefix=".mem_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path_str, path)
    except BaseException:
        # Don't leave temp files lying around on any failure.
        try:
            os.unlink(tmp_path_str)
        except OSError:
            pass
        raise


def _char_count(entries: list[str]) -> int:
    """Joined-byte length, accounting for the delimiters between entries."""
    if not entries:
        return 0
    return len(ENTRY_DELIMITER.join(entries))


def _state_session_id(state: Any) -> str | None:
    """The run's ``session_id`` from injected graph state, if it has one."""
    if state is None:
        return None
    sid = state.get("session_id") if isinstance(state, dict) else getattr(state, "session_id", None)
    return sid if isinstance(sid, str) and sid else None


def _write_and_record(
    path: Path,
    entries: list[str],
    *,
    target: Target,
    action: str,
    session_id: str | None,
    tool_call_id: str | None,
    home: Path | None = None,
) -> str | None:
    """Write *entries* to *path* and append the change to the audit log (gh #222).

    Returns a note when the write succeeded but the audit row could not be
    written, else ``None``. The audit log never fails the write.
    """
    before = memory_audit.read_bytes(path)
    _write_entries_atomic(path, entries)
    _id, note = memory_audit.record_memory_mutation(
        target=target,
        action=action,
        path=path,
        before=before,
        after=memory_audit.read_bytes(path),
        source="agent",
        session_id=session_id,
        tool_call_id=tool_call_id,
        home=home,
    )
    return note


# ── Snapshot rendering ───────────────────────────────────────────────


def _render_block(target: Target, entries: list[str], char_limit: int) -> str:
    """Format a memory block for system-prompt injection. Empty entries → ``""``."""
    if not entries:
        return ""

    content = ENTRY_DELIMITER.join(entries)
    current = len(content)
    pct = min(100, int((current / char_limit) * 100)) if char_limit > 0 else 0

    if target == "user":
        header = f"USER PROFILE (who the user is) [{pct}% — {current:,}/{char_limit:,} chars]"
    else:
        header = f"MEMORY (your personal notes) [{pct}% — {current:,}/{char_limit:,} chars]"
    sep = "═" * 46
    return f"{sep}\n{header}\n{sep}\n{content}"


def _sanitize_for_snapshot(entries: list[str], filename: str) -> list[str]:
    """Replace threat-matching entries with ``[BLOCKED: ...]`` placeholders.

    Run only against the snapshot — live disk state keeps raw text so the
    user can inspect and remove poisoned entries. See module docstring.
    """
    sanitized: list[str] = []
    for entry in entries:
        if not entry or entry.startswith("[BLOCKED:"):
            sanitized.append(entry)
            continue
        reason = threat_patterns.scan(entry, scope="memory")
        if reason:
            logger.warning("Memory entry from %s blocked at load: %s", filename, reason)
            sanitized.append(
                f"[BLOCKED: {filename} entry {reason}. "
                f"Use memory(action='read', target=...) to inspect and "
                f"memory(action='remove', ...) to delete.]"
            )
        else:
            sanitized.append(entry)
    return sanitized


def build_snapshot(
    *,
    memory_char_limit: int = DEFAULT_MEMORY_CHAR_LIMIT,
    user_char_limit: int = DEFAULT_USER_CHAR_LIMIT,
    memory_enabled: bool = True,
    user_profile_enabled: bool = True,
    home: Path | None = None,
) -> dict[str, str]:
    """Return ``{"memory_snapshot": ..., "user_snapshot": ...}`` from disk.

    Pure function — useful for tests and for the prompt-assembly middleware to
    rebuild the snapshot on demand (e.g. ``/reload`` slash command). A layer
    that is turned off (gh #228) is not read and its snapshot is ``""``.
    ``home`` reads that home instead of the environment's (gh #285).
    """
    _memory_dir(home).mkdir(parents=True, exist_ok=True)
    mem_entries = _read_entries(_file_for("memory", home)) if memory_enabled else []
    usr_entries = _read_entries(_file_for("user", home)) if user_profile_enabled else []

    # Dedupe before sanitizing — keeps placeholders deterministic in tests.
    mem_entries = list(dict.fromkeys(mem_entries))
    usr_entries = list(dict.fromkeys(usr_entries))

    sanitized_mem = _sanitize_for_snapshot(mem_entries, "MEMORY.md")
    sanitized_usr = _sanitize_for_snapshot(usr_entries, "USER.md")

    return {
        "memory_snapshot": _render_block("memory", sanitized_mem, memory_char_limit),
        "user_snapshot": _render_block("user", sanitized_usr, user_char_limit),
    }


# ── Tool factory ─────────────────────────────────────────────────────


_TARGET_LINES = {
    "memory": "  memory — your own notes (environment facts, conventions, tool quirks).\n",
    "user": "  user   — who the user is (preferences, role, communication style).\n",
}


def _tool_description(targets: tuple[str, ...]) -> str:
    """The ``memory`` tool's description, naming only the layers that are on (gh #228)."""
    lines = "".join(_TARGET_LINES[t] for t in ("memory", "user") if t in targets)
    off = ""
    if "user" not in targets:
        off = (
            "The user profile is turned off (memory.user_profile_enabled = false): target 'user' is refused, "
            "and personal facts about the user (name, preferences, role) must not be saved under 'memory' either.\n"
        )
    elif "memory" not in targets:
        off = "Your own notes are turned off (memory.memory_enabled = false): target 'memory' is refused.\n"
    return (
        "Save durable information to persistent memory that survives across sessions. "
        "Memory is injected into future turns, so keep it compact and focused on facts "
        "that will still matter later.\n\n"
        "Actions:\n"
        "  add     — append a new entry (rejects if char-limit would overflow).\n"
        "  replace — overwrite the entry at `index` with `entry` (refused if another entry "
        "already says exactly that; `remove` the one you no longer need instead).\n"
        "  remove  — drop the entry at `index`.\n"
        "  read    — return current on-disk entries (NOT the system-prompt snapshot, "
        "             which is frozen for the session).\n\n"
        "Targets:\n"
        f"{lines}{off}\n"
        "IMPORTANT: writes update disk immediately and are visible to future sessions, "
        "but the CURRENT session's system prompt is FROZEN — that's intentional, it "
        "preserves the prefix cache. Don't write the same fact twice expecting the "
        "second turn to see it."
    )


def _make_memory_tool(
    *,
    memory_char_limit: int,
    user_char_limit: int,
    targets: tuple[str, ...] = ("memory", "user"),
    home: Path | None = None,
):
    """Build the ``memory`` tool bound to the configured char limits.

    The tool is built as a closure (not a module-level function) so the
    char limits travel with the middleware instance — letting two
    differently-configured middlewares coexist in tests. ``targets`` names the
    layers that are on; the tool refuses the others (gh #228). ``home`` ties the
    tool to one home (gh #285); ``None`` reads the environment on every call.
    """

    def _limit_for(target: Target) -> int:
        return user_char_limit if target == "user" else memory_char_limit

    def _format_response(action: str, target: Target, entries: list[str], message: str, audit_note: str | None = None) -> str:
        current = _char_count(entries)
        limit = _limit_for(target)
        pct = min(100, int((current / limit) * 100)) if limit > 0 else 0
        # ``action`` lets hosts tell what happened from the result alone: the
        # MemoryExtractor needs it for the "user memory added" callout (gh #246).
        body: dict[str, Any] = {
            "success": True,
            "action": action,
            "target": target,
            "message": message,
            "entries": entries,
            "entry_count": len(entries),
            "usage": f"{pct}% — {current:,}/{limit:,} chars",
        }
        if audit_note:
            # The write is on disk; only its audit row is missing (gh #222).
            body["audit_note"] = audit_note
        return json.dumps(body, ensure_ascii=False)

    def _format_error(action: str | None, message: str, **extra: Any) -> str:
        body: dict[str, Any] = {"success": False}
        if action is not None:  # None when the call failed validation before dispatch
            body["action"] = action
        body.update(error=message, **extra)
        return json.dumps(body, ensure_ascii=False)

    def memory(
        action: Action,
        target: Target,
        entry: str = "",
        index: int | None = None,
        tool_call_id: Annotated[str, InjectedToolCallId] = "",
        state: Annotated[Any, InjectedState] = None,
    ) -> Command:
        """Single entry-point for memory mutations + reads."""
        # The run's own session, so the audit row leads back to the conversation
        # that caused the change. A review fork has none in its state; its parent
        # sets one through ``memory_mutation_context``.
        session_id = _state_session_id(state)

        def _commit(new_entries: list[str], audit_action: str) -> str | None:
            return _write_and_record(
                path,
                new_entries,
                target=target,
                action=audit_action,
                session_id=session_id,
                tool_call_id=tool_call_id or None,
                home=home,
            )

        # Validate target up front — anything else is a programming bug,
        # not a recoverable user error.
        if target not in ("memory", "user"):
            payload = _format_error(action, f"Invalid target {target!r}. Use 'memory' or 'user'.")
            return Command(
                update={
                    "messages": [ToolMessage(content=payload, tool_call_id=tool_call_id)],
                }
            )

        if target not in targets:
            # gh #228: the layer is turned off. Refuse before touching the file,
            # reads included: an off layer must not reach the model at all.
            payload = _format_error(action, _disabled_message(target))
            return Command(update={"messages": [ToolMessage(content=payload, tool_call_id=tool_call_id)]})

        path = _file_for(target, home)
        limit = _limit_for(target)
        entries = _read_entries(path)  # always read fresh — picks up sister-session writes

        # ── action dispatch ──
        if action == "read":
            payload = _format_response(action, target, entries, "Current entries on disk.")

        elif action == "add":
            clean = (entry or "").strip()
            if not clean:
                payload = _format_error(action, "entry is required for action='add'.")
            else:
                # Threat-scan on write too: if it's poisoned, the user will see
                # the rejection immediately rather than discovering it next
                # session when the snapshot replaces it with [BLOCKED: ...].
                reason = threat_patterns.scan(clean, scope="memory")
                if reason:
                    payload = _format_error(
                        action,
                        f"Rejected: entry {reason}. Memory enters the system prompt and must not contain injection payloads.",
                    )
                elif clean in entries:
                    payload = _format_response(action, target, entries, "Entry already exists (no duplicate added).")
                else:
                    new_entries = [*entries, clean]
                    new_total = _char_count(new_entries)
                    if new_total > limit:
                        payload = _format_error(
                            action,
                            f"Memory at {_char_count(entries):,}/{limit:,} chars. "
                            f"Adding this entry ({len(clean)} chars) would exceed the "
                            f"limit. Replace or remove existing entries first.",
                            current_entries=entries,
                            usage=f"{_char_count(entries):,}/{limit:,}",
                        )
                    else:
                        note = _commit(new_entries, "add")
                        payload = _format_response(action, target, new_entries, "Entry added.", note)

        elif action == "replace":
            clean = (entry or "").strip()
            if index is None:
                payload = _format_error(action, "index is required for action='replace'.")
            elif not clean:
                payload = _format_error(action, "entry is required for action='replace'. Use 'remove' to delete.")
            elif index < 0 or index >= len(entries):
                payload = _format_error(
                    action,
                    f"index {index} out of range (0..{len(entries) - 1}). Use action='read' first to see current entries.",
                    entries=entries,
                )
            else:
                reason = threat_patterns.scan(clean, scope="memory")
                # The test ``add`` uses (``clean in entries``), minus the entry being
                # replaced: replacing an entry with its own text is the no-op below.
                twin = None if entries[index] == clean else next((j for j, e in enumerate(entries) if e == clean), None)
                if reason:
                    payload = _format_error(action, f"Rejected: replacement entry {reason}.")
                elif twin is not None:
                    # gh #226: ``add`` refuses a repeat, and ``replace`` used to write
                    # one. Refuse rather than merge: a ``replace`` that quietly became
                    # a removal would shift every later index under the caller, and
                    # the entry at ``index`` should go only when the caller says so.
                    payload = _format_error(
                        action,
                        f"Entry {twin} already says that, so replacing entry {index} with it would store the same "
                        f"entry twice. Nothing was changed. To merge the two, drop this one instead: "
                        f"memory(action='remove', target='{target}', index={index}).",
                        entries=entries,
                    )
                else:
                    test_entries = list(entries)
                    test_entries[index] = clean
                    new_total = _char_count(test_entries)
                    if new_total > limit:
                        payload = _format_error(
                            action,
                            f"Replacement would put memory at {new_total:,}/{limit:,} "
                            f"chars. Shorten the new content or remove other entries first.",
                        )
                    elif test_entries == entries:
                        payload = _format_response(action, target, entries, f"Entry at index {index} already says that.")
                    else:
                        note = _commit(test_entries, "replace")
                        payload = _format_response(action, target, test_entries, f"Entry at index {index} replaced.", note)

        elif action == "remove":
            if index is None:
                payload = _format_error(action, "index is required for action='remove'.")
            elif index < 0 or index >= len(entries):
                payload = _format_error(
                    action,
                    f"index {index} out of range (0..{len(entries) - 1}). Use action='read' first to see current entries.",
                    entries=entries,
                )
            else:
                new_entries = list(entries)
                removed = new_entries.pop(index)
                note = _commit(new_entries, "remove")
                payload = _format_response(
                    action,
                    target,
                    new_entries,
                    f"Removed entry at index {index}: {removed[:60]}…"
                    if len(removed) > 60
                    else f"Removed entry at index {index}: {removed}",
                    note,
                )

        else:
            payload = _format_error(action, f"Unknown action {action!r}. Use: add, replace, remove, read.")

        # On any successful write OR read, reset the nudge counter so the
        # reflection middleware doesn't immediately re-prompt. We can be a
        # bit liberal here — a no-op read is still "the agent thought about
        # memory this turn".
        return Command(
            update={
                "messages": [ToolMessage(content=payload, tool_call_id=tool_call_id)],
                "turns_since_memory": 0,
            }
        )

    # Offer only the layers that are on (gh #228): the schema the model sees lists
    # just those targets, so a turned-off layer isn't something it can pick. The
    # annotation is set on the function itself because this module uses
    # ``from __future__ import annotations`` and a local alias wouldn't resolve.
    offered = tuple(t for t in ("memory", "user") if t in targets)
    # ``enum`` even for one value: pydantic writes a one-value Literal as ``const``,
    # which not every provider's tool schema accepts.
    memory.__annotations__["target"] = Annotated[
        Literal[offered],  # type: ignore[valid-type]
        WithJsonSchema({"type": "string", "enum": list(offered)}),
    ]

    def _on_invalid(err: Any) -> str:
        # A call that names an off layer anyway fails the schema. Answer with the
        # same refusal the body gives, not a raw validation error.
        for problem in getattr(err, "errors", list)():
            value = problem.get("input")
            if tuple(problem.get("loc") or ())[:1] == ("target",) and value in _TARGET_SWITCH and value not in targets:
                return _format_error(None, _disabled_message(value))
        return _format_error(None, f"Invalid arguments for memory: {err}")

    memory_tool = tool("memory", description=_tool_description(targets))(memory)
    memory_tool.handle_validation_error = _on_invalid
    return memory_tool


# ── Middleware ───────────────────────────────────────────────────────


class MemoryToolMiddleware(AgentMiddleware):
    """Loads the memory snapshot at session start; exposes the ``memory`` tool.

    Mid-session ``memory`` tool calls hit disk immediately but do not mutate
    ``state["memory_snapshot"]`` / ``state["user_snapshot"]`` — that's the
    invariant the prefix-cache discipline (SPEC §6) relies on. The snapshot
    refreshes on the next session start.
    """

    state_schema = MemoryStateExt

    def __init__(
        self,
        *,
        memory_char_limit: int = DEFAULT_MEMORY_CHAR_LIMIT,
        user_char_limit: int = DEFAULT_USER_CHAR_LIMIT,
        memory_enabled: bool = True,
        user_profile_enabled: bool = True,
        home: Path | None = None,
    ) -> None:
        """Initialize the middleware.

        Args:
            memory_char_limit: Joined-byte limit for MEMORY.md (default 2200,
                per SPEC §2 and Hermes verbatim).
            user_char_limit: Joined-byte limit for USER.md (default 1375).
            memory_enabled: ``memory.memory_enabled``. ``False`` keeps MEMORY.md
                out of the snapshot and makes the tool refuse ``target="memory"``.
            user_profile_enabled: ``memory.user_profile_enabled``. The same for
                USER.md and ``target="user"``. With both off no tool is bound.
            home: The home the snapshot, the tool and its audit rows use (gh #285).
                ``None`` reads the environment on each use.
        """
        self.home = home
        self.memory_char_limit = memory_char_limit
        self.user_char_limit = user_char_limit
        self.memory_enabled = memory_enabled
        self.user_profile_enabled = user_profile_enabled
        targets = tuple(t for t, on in (("memory", memory_enabled), ("user", user_profile_enabled)) if on)
        # Tools attribute is read by `create_agent` at compile time.
        self.tools = (
            [_make_memory_tool(memory_char_limit=memory_char_limit, user_char_limit=user_char_limit, targets=targets, home=home)]
            if targets
            else []
        )

    @classmethod
    def from_config(cls, cfg: Any) -> MemoryToolMiddleware:
        """Build from a resolved ``HermesConfig``: char limits, both layer switches (gh #228) and home."""
        return cls(
            memory_char_limit=cfg.memory_char_limit,
            user_char_limit=cfg.memory_user_char_limit,
            memory_enabled=bool(cfg.memory_enabled),
            user_profile_enabled=bool(cfg.memory_user_profile_enabled),
            home=cfg.home_override,
        )

    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Build the frozen snapshot from disk and seat it in state.

        Skips re-build if the snapshot is already populated — supports the
        ``deepagents``/langgraph thread-resume case where ``before_agent`` runs
        again on the same compiled graph.
        """
        # Idempotent: once this thread has its snapshot (a resumed thread, or the
        # next turn of the same one), don't reload. The snapshot is frozen by
        # definition. Check the flag, not the keys: a compiled graph pre-seeds the
        # str channels with "" (see MemoryStateExt).
        if state.get("memory_snapshot_loaded"):
            return None

        snapshot = build_snapshot(
            memory_char_limit=self.memory_char_limit,
            user_char_limit=self.user_char_limit,
            memory_enabled=self.memory_enabled,
            user_profile_enabled=self.user_profile_enabled,
            home=self.home,
        )
        # Seed turns_since_memory if absent — first turn after fresh start.
        return {
            **snapshot,
            "memory_snapshot_loaded": True,
            "turns_since_memory": state.get("turns_since_memory", 0),
        }


__all__ = [
    "DEFAULT_MEMORY_CHAR_LIMIT",
    "DEFAULT_USER_CHAR_LIMIT",
    "ENTRY_DELIMITER",
    "MemoryStateExt",
    "MemoryToolMiddleware",
    "build_snapshot",
    "enabled_targets",
    "layer_note",
]
