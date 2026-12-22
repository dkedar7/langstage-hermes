"""33-toolset enumeration for ``langstage-hermes`` (SPEC §11).

Mirrors the toolset taxonomy from Hermes's ``toolsets.py`` so user-facing
``hermes tools`` / config behavior is identical. In v1 only a subset of these
toolsets has concrete tool implementations — the rest are entry points listed
in :data:`TOOLSETS` so the enum exists, slash commands can reference them,
and the gating wiring (``[agent.disabled_toolsets]``) round-trips correctly
through ``HermesConfig``.

The 33 toolsets here are the LEAF set Hermes ships — the additional
``hermes-<platform>`` composite toolsets in the upstream file (``hermes-cli``,
``hermes-telegram``, …) belong to the messaging gateway, which is explicitly
out of scope per SPEC §0.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langstage_hermes.tools.registry import HermesToolRegistry


# ── 33-toolset enumeration ────────────────────────────────────────────
#
# Each key is the canonical toolset name; each value is the list of tool
# names that compose it. Tool names match Hermes's wire shape so skill
# definitions (`requires_tools`, `fallback_for_tools`) port verbatim.

TOOLSETS: dict[str, list[str]] = {
    # ── Web / search ──────────────────────────────────────────────────
    "web": ["web_search", "web_extract"],
    "search": ["web_search"],
    "x_search": ["x_search"],
    # ── Vision / generative media ────────────────────────────────────
    "vision": ["vision_analyze"],
    "video": ["video_analyze"],
    "image_gen": ["image_generate"],
    "video_gen": ["video_generate"],
    # ── OS / process / files ─────────────────────────────────────────
    "computer_use": ["computer_use"],
    "terminal": ["terminal", "process"],
    "file": ["read_file", "write_file", "patch", "search_files"],
    # ── Reasoning / planning ─────────────────────────────────────────
    "moa": ["mixture_of_agents"],
    "todo": ["todo"],
    # ── Skills / memory / search ─────────────────────────────────────
    "skills": ["skills_list", "skill_view", "skill_manage"],
    "memory": ["memory", "memory_recall"],
    "context_engine": [],
    "session_search": ["session_search"],
    # ── Browser automation ───────────────────────────────────────────
    "browser": [
        "browser_navigate",
        "browser_snapshot",
        "browser_click",
        "browser_type",
        "browser_scroll",
        "browser_back",
        "browser_press",
        "browser_get_images",
        "browser_vision",
        "browser_console",
        "browser_cdp",
        "browser_dialog",
    ],
    # ── Scheduling / interaction ─────────────────────────────────────
    "cronjob": ["cronjob"],
    "messaging": ["send_message"],
    "tts": ["text_to_speech"],
    "clarify": ["clarify"],
    "code_execution": ["execute_code"],
    "delegation": ["delegate_task"],
    # ── External integrations ────────────────────────────────────────
    "homeassistant": [
        "ha_list_entities",
        "ha_get_state",
        "ha_list_services",
        "ha_call_service",
    ],
    "kanban": [
        "kanban_show",
        "kanban_list",
        "kanban_complete",
        "kanban_block",
        "kanban_heartbeat",
        "kanban_comment",
        "kanban_create",
        "kanban_link",
        "kanban_unblock",
    ],
    "discord": ["discord"],
    "discord_admin": ["discord_admin"],
    "yuanbao": [
        "yb_query_group_info",
        "yb_query_group_members",
        "yb_send_dm",
        "yb_search_sticker",
        "yb_send_sticker",
    ],
    "feishu_doc": ["feishu_doc_read"],
    "feishu_drive": [
        "feishu_drive_list_comments",
        "feishu_drive_list_comment_replies",
        "feishu_drive_reply_comment",
        "feishu_drive_add_comment",
    ],
    "spotify": [
        "spotify_playback",
        "spotify_devices",
        "spotify_queue",
        "spotify_search",
        "spotify_playlists",
        "spotify_albums",
        "spotify_library",
    ],
    # ── Scenario composites (Hermes parity) ──────────────────────────
    # These don't add new tool names of their own beyond what they
    # compose, but Hermes ships them as named toolsets and config
    # references rely on them, so they count toward the 33.
    "debugging": ["terminal", "process"],
    "safe": [],
}

# Sanity check at import time — protects against accidentally drifting from
# the SPEC count when editing this file.
assert len(TOOLSETS) == 33, f"TOOLSETS must contain exactly 33 entries (per SPEC §11); got {len(TOOLSETS)}"


# Toolsets with at least one concrete implementation in v0.1.0. The rest are
# enum-only — they exist so config (``[agent].disabled_toolsets``) and slash
# commands can reference them but won't actually surface any tools until a
# v0.2+ release (or a plugin) registers their handlers.
#
# ``clarify`` has a tool module (``tools/clarify.py``) but the agent factory
# doesn't bind it: it needs a host that pauses for the answer (gh #205).
# ``cronjob`` (``cron/tool.py``) is opt-in. An agent that schedules its own
# unattended runs used to be a step only the `cron` CLI took (gh #205); with
# ``[cron] agent_tool = true`` the factory binds it, and the actions that start
# or restart unattended runs (create / resume / run-now) pause for the user's
# approval first. Cron runs never get it (``_CRON_ALWAYS_STRIPPED``).
IMPLEMENTED_TOOLSETS: set[str] = {
    "file",
    "todo",
    "skills",
    "memory",
    "session_search",
    "terminal",
    "delegation",
    "cronjob",
}

# The tool names the model is actually given for each implemented toolset.
# deepagents supplies the file/terminal/todo/delegation tools under its own
# names, not the Hermes wire names in TOOLSETS (gh #205).
BOUND_TOOLS: dict[str, list[str]] = {
    "file": ["ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep"],
    "terminal": ["execute"],
    "todo": ["write_todos"],
    "delegation": ["task"],
    "skills": ["skills_list", "skill_view", "skill_manage"],
    "memory": ["memory"],
    "session_search": ["session_search"],
    "cronjob": ["cronjob"],
}

# A caveat printed next to a toolset by `tools` and `/tools`.
TOOLSET_NOTES: dict[str, str] = {
    "terminal": "only with a sandbox backend (create_hermes_agent(backend=...)); the default workspace backend has no shell",
    "memory": 'also memory_recall when memory.provider is set (e.g. "markdown")',
    "cronjob": "off unless [cron] agent_tool = true; create, resume and run-now ask for your approval first",
}


# ── Helpers ───────────────────────────────────────────────────────────


def all_toolset_names() -> list[str]:
    """Return every toolset name, sorted."""
    return sorted(TOOLSETS.keys())


def tools_for(toolset: str) -> list[str]:
    """Return the tool names declared for ``toolset``, or ``[]`` if unknown."""
    return list(TOOLSETS.get(toolset, []))


def is_implemented(toolset: str) -> bool:
    """Return whether v0.1.0 ships a concrete implementation for ``toolset``."""
    return toolset in IMPLEMENTED_TOOLSETS


# The tools the agent factory actually binds, by toolset. deepagents names the
# file/terminal/todo/delegation tools differently from Hermes's wire names in
# TOOLSETS, so filtering by TOOLSETS alone would miss them (gh #197).
BOUND_TOOL_TOOLSETS: dict[str, str] = {
    name: toolset for toolset in ("file", "terminal", "todo", "delegation") for name in BOUND_TOOLS[toolset]
}


def bound_tools_for(toolset: str) -> list[str]:
    """Return the tool names the model is given for ``toolset`` (``[]`` if it binds none)."""
    return list(BOUND_TOOLS.get(toolset, []))


def toolset_of(tool_name: str) -> str | None:
    """Return the toolset a tool belongs to, or ``None`` for a tool outside the taxonomy."""
    if tool_name in BOUND_TOOL_TOOLSETS:
        return BOUND_TOOL_TOOLSETS[tool_name]
    for toolset, names in TOOLSETS.items():
        # Composites ("search", "debugging") reuse names from a primary toolset;
        # the first match is the primary one by dict order.
        if tool_name in names:
            return toolset
    return None


def tool_allowed(tool_name: str, enabled: set[str]) -> bool:
    """Whether a tool may be bound when only ``enabled`` toolsets are on.

    A tool outside the taxonomy (a caller's own tool, a plugin's) is never
    filtered: ``disabled_toolsets`` names toolsets, not arbitrary tools.
    """
    toolset = toolset_of(tool_name)
    return toolset is None or toolset in enabled


def unknown_toolsets(names: list[str] | tuple[str, ...] | set[str] | None) -> list[str]:
    """Return the entries of ``names`` that aren't toolsets, sorted."""
    return sorted({n for n in (names or ()) if n not in TOOLSETS})


def config_off_reason(toolset: str, cfg) -> str | None:
    """Why the resolved config keeps ``toolset`` from the model, or ``None`` (gh #220).

    Mirrors what ``create_hermes_agent`` binds: a toolset named in
    ``agent.disabled_toolsets`` is off, and ``cronjob`` is also off unless
    ``[cron] agent_tool = true``. ``cfg`` is a resolved ``HermesConfig``.
    """
    if toolset in set(getattr(cfg, "agent_disabled_toolsets", None) or ()):
        return "disabled by agent.disabled_toolsets"
    if toolset == "cronjob" and not getattr(cfg, "cron_agent_tool", False):
        return "off: [cron] agent_tool = false"
    if toolset == "memory" and not getattr(cfg, "memory_enabled", True) and not getattr(cfg, "memory_user_profile_enabled", True):
        # gh #228: both layers off leaves the memory tool unbound.
        return "off: memory.memory_enabled and memory.user_profile_enabled = false"
    return None


RECALL_TURN_ON = 'set [memory] provider = "markdown" (or LANGSTAGE_HERMES_MEMORY_PROVIDER=markdown)'


def memory_provider_problem(cfg) -> str | None:
    """Why ``memory.provider`` can't be used, or ``None`` (unset, or registered).

    A name that isn't registered (a typo, the wrong case, a provider that isn't
    shipped) makes the agent fall back to the no-op provider at build time (#37),
    so ``memory_recall`` is never given. ``doctor`` and ``verify`` fail on it (gh #263);
    ``tools`` and ``memory notes`` print the same line.
    """
    from langstage_hermes.memory.provider import NoopMemoryProvider, available_providers, ensure_builtin_providers, get_provider

    name = getattr(cfg, "memory_provider", "") or ""
    if not name:
        return None
    ensure_builtin_providers()
    try:
        get_provider(name)
    except KeyError:
        known = [p for p in available_providers() if p and not issubclass(get_provider(p), NoopMemoryProvider)]
        return f"memory.provider = {name!r} is not a registered provider (available: {', '.join(known)})"
    return None


def recall_off_reason(cfg, *, provider: str | None = None) -> str | None:
    """Why the model isn't given ``memory_recall``, or ``None`` when it is (gh #261).

    Mirrors ``create_hermes_agent``: a registered, non-no-op ``memory.provider``
    adds the tool, and the build drops it along with the rest of the ``memory``
    toolset. With ``provider`` given, the configured provider must also be that
    one (``memory notes`` previews only the bundled ``markdown`` provider).
    """
    from langstage_hermes.memory.provider import NoopMemoryProvider, ensure_builtin_providers, get_provider

    name = getattr(cfg, "memory_provider", "") or ""
    if not name:
        return f"memory.provider is not set; {RECALL_TURN_ON} to turn it on"
    problem = memory_provider_problem(cfg)
    if problem:
        return problem
    ensure_builtin_providers()
    cls = get_provider(name)
    if issubclass(cls, NoopMemoryProvider):
        return f"memory.provider is the no-op provider; {RECALL_TURN_ON} to turn it on"
    if provider is not None and name != provider:
        return f"memory.provider = {name!r}, which doesn't read these notes; {RECALL_TURN_ON} to use them"
    off = config_off_reason("memory", cfg)
    if off:
        return f"the memory toolset is {off.removeprefix('off: ')}" if off.startswith("disabled") else off.removeprefix("off: ")
    return None


def given_tools_for(toolset: str, cfg) -> list[str]:
    """``bound_tools_for`` plus ``memory_recall`` when the resolved config binds it (gh #261)."""
    names = bound_tools_for(toolset)
    if toolset == "memory" and cfg is not None and recall_off_reason(cfg) is None:
        names.append("memory_recall")
    return names


def toolset_note(toolset: str, cfg) -> str | None:
    """The caveat ``tools`` and ``/tools`` print under ``toolset`` for this config."""
    if toolset != "memory" or cfg is None:
        return TOOLSET_NOTES.get(toolset)
    if config_off_reason("memory", cfg):
        return None  # the header already says why the whole toolset is off
    off = recall_off_reason(cfg)
    return None if off is None else f"memory_recall off: {off}"


def backend_has_shell(backend) -> bool:
    """Whether ``backend`` runs commands, so deepagents gives the model ``execute`` (gh #251).

    The default workspace backend (a ``FilesystemBackend``) has no shell; a
    ``SandboxBackendProtocol`` backend passed to ``create_hermes_agent(backend=...)`` does.
    """
    try:
        from deepagents.middleware.filesystem import supports_execution
    except ImportError:  # older deepagents
        from deepagents.backends.protocol import SandboxBackendProtocol

        return isinstance(backend, SandboxBackendProtocol)
    return supports_execution(backend)


NO_SHELL_REASON = "off: no sandbox backend; the default workspace backend has no shell"


def resolve_enabled(
    *,
    disabled_toolsets: list[str] | tuple[str, ...] | set[str] | None = None,
    platform: str = "cli",
) -> set[str]:
    """Compute the set of toolset names that should be active for a session.

    Implements the v1 slice of the SPEC §11 filtering: start from every
    toolset, drop anything in ``disabled_toolsets``. The ``platform`` argument
    is accepted for parity with Hermes's per-platform overrides (e.g. cron
    strips ``clarify`` / ``cronjob`` / ``messaging``); platform gating proper
    lives in the cron/gateway subsystems rather than here.
    """
    disabled = set(disabled_toolsets or ())
    return {name for name in TOOLSETS if name not in disabled}


def register_implemented_tools(
    registry: HermesToolRegistry,
    *,
    file_tools: list | None = None,
    todo_tool=None,
    clarify_tool=None,
    skills_tools: list | None = None,
    memory_tool=None,
    session_search_tool=None,
    terminal_tools: list | None = None,
) -> None:
    """Register the v0.1.0 implemented tools into ``registry``.

    All arguments are optional so callers can wire up subsystems incrementally
    (the file toolset depends on a ``FilesystemBackend`` instance the agent
    factory provides; the session_search tool depends on the SQLite store;
    etc.). Each argument is the already-constructed tool callable / list of
    callables — this function only fans them out into the registry under the
    right toolset names, it does not build them.

    Keeping the wiring centralized here means the toolset → tool mapping has
    exactly one source of truth (the ``TOOLSETS`` dict above), and callers
    don't have to memorize which toolset string each tool belongs to.
    """
    if file_tools:
        for t in file_tools:
            registry.register(t, toolset="file")
    if todo_tool is not None:
        registry.register(todo_tool, toolset="todo")
    if clarify_tool is not None:
        registry.register(clarify_tool, toolset="clarify")
    if skills_tools:
        for t in skills_tools:
            registry.register(t, toolset="skills")
    if memory_tool is not None:
        registry.register(memory_tool, toolset="memory")
    if session_search_tool is not None:
        registry.register(session_search_tool, toolset="session_search")
    if terminal_tools:
        for t in terminal_tools:
            registry.register(t, toolset="terminal")


__all__ = [
    "BOUND_TOOLS",
    "IMPLEMENTED_TOOLSETS",
    "TOOLSETS",
    "TOOLSET_NOTES",
    "all_toolset_names",
    "bound_tools_for",
    "given_tools_for",
    "is_implemented",
    "recall_off_reason",
    "register_implemented_tools",
    "resolve_enabled",
    "tools_for",
    "toolset_note",
]
