"""The compiled Hermes agent.

This module is the entry point hosts target via
``DEEPAGENT_AGENT_SPEC=langstage_hermes.agent:graph``. It owns the
**middleware stack ordering** (see SPEC §4) and is the only place that
knows how the subsystems fit together.

Two public surfaces:

* :func:`create_hermes_agent` — build a fresh compiled graph from a
  :class:`~langstage_hermes.config.HermesConfig`. Each call returns an
  independent ``CompiledStateGraph`` with its own checkpointer + store
  references; callers can swap models or workspaces per agent.
* :data:`graph` — a module-level instance built from
  ``HermesConfig.resolve()`` for hosts that want a ready-to-use graph.
  Constructed lazily on first attribute access so ``import``-time has
  no side effects.

Per SPEC §1 (D8), we deliberately do NOT use ``deepagents.create_deep_agent``
because it appends user middleware *after* the defaults and always prepends
``BASE_AGENT_PROMPT``. We need to own the middleware list end-to-end and
own the system prompt, so we call ``langchain.agents.create_agent`` directly
and assemble the middleware ourselves.
"""

from __future__ import annotations

import copy
import functools
import logging
import os
import uuid
from pathlib import Path
from typing import Any

from langstage_core import workspace_root

from langstage_hermes.budget import IterationBudgetMiddleware
from langstage_hermes.caching import AnthropicCachingS3Middleware
from langstage_hermes.compression import HermesCompressionMiddleware
from langstage_hermes.config import HermesConfig
from langstage_hermes.curator import CuratorMiddleware
from langstage_hermes.memory.provider import (
    NoopMemoryProvider,
    ensure_builtin_providers,
    get_provider,
)
from langstage_hermes.memory.recall import ProviderRecallMiddleware, wants_recall
from langstage_hermes.memory.tool import MemoryToolMiddleware, enabled_targets
from langstage_hermes.model_override import ModelOverrideMiddleware
from langstage_hermes.plugins.event_bus import PluginEventBus
from langstage_hermes.prompts import PromptAssemblyMiddleware
from langstage_hermes.reflection import ReflectionMiddleware, build_review_subagent
from langstage_hermes.search.session_search import make_session_search_tool
from langstage_hermes.skills.library import SkillLibrary, format_load_error, skill_search_dirs
from langstage_hermes.skills.loader import SkillLoaderMiddleware
from langstage_hermes.skills.tools import make_skill_tools
from langstage_hermes.store.recorder import HermesStateRecorderMiddleware
from langstage_hermes.store.sqlite_fts import SqliteFtsStore
from langstage_hermes.tools.toolsets import backend_has_shell, resolve_enabled, tool_allowed, unknown_toolsets
from langstage_hermes.workspace_paths import WorkspacePathMiddleware

log = logging.getLogger(__name__)


def _default_skill_dirs(cfg: HermesConfig) -> list[Path]:
    """Every skill search dir, in precedence order (see :func:`skill_search_dirs`)."""
    return skill_search_dirs(cfg)[0]


def _alias_openrouter_key(model_id: str) -> None:
    """Wire ``OPENROUTER_API_KEY`` to the OpenAI client for ``openai:*`` models.

    The README advertises ``OPENROUTER_API_KEY`` as a drop-in alternative to
    ``OPENAI_API_KEY``, but ``ChatOpenAI`` only reads ``OPENAI_API_KEY``. When an
    ``openai:*`` model is selected with only ``OPENROUTER_API_KEY`` set, alias it
    (and default the base URL to OpenRouter) so the documented path — which
    ``verify``/``doctor`` already accept as a satisfied key — actually works
    instead of failing with "Missing credentials" at build. (gh #33)
    """
    if model_id.startswith("openai:") and os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
        os.environ.setdefault("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")


def _init_chat_model(model_id: str | None, **kwargs: Any) -> Any:
    """Wrap ``langchain.chat_models.init_chat_model`` so a ``None`` returns a sentinel default.

    ``kwargs`` go to the model's constructor (``max_tokens`` from ``model.max_tokens``).
    """
    from langchain.chat_models import init_chat_model

    if not model_id:
        # Must match HermesConfig.model_default (SPEC §2) — a stale literal here
        # silently disagreed with the configured default (gh #-dogfood).
        model_id = "anthropic:claude-sonnet-4-6"

    _alias_openrouter_key(model_id)
    return init_chat_model(model_id, **kwargs)


def main_model_kwargs(cfg: HermesConfig) -> dict[str, Any]:
    """Constructor kwargs for the main model from config: ``model.max_tokens`` when set (gh #269)."""
    return {"max_tokens": cfg.model_max_tokens} if cfg.model_max_tokens else {}


def compression_context_length(cfg: HermesConfig) -> int:
    """The window ``compression.threshold`` is a fraction of: ``model.context_length``, else 200k (gh #269)."""
    return cfg.model_context_length or 200_000


# ── shared construction (create_hermes_agent + hermes_middleware) ─────────
#
# Both entry points build the same store, skill library, models, toolset filter and
# review subagent through these helpers, so the full agent and the embeddable
# middleware (langstage_hermes.embed) can't drift apart.


def _open_store(cfg: HermesConfig, store: Any = None) -> tuple[Any, Path]:
    """The FTS5 store at ``<HERMES_HOME>/state.db`` (or the caller's), and its db path."""
    if store is not None:
        db_path = Path(getattr(store, "_db_path", None) or cfg.hermes_home / "state.db")
        return store, db_path
    db_path = cfg.hermes_home / "state.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteFtsStore(db_path=str(db_path)), db_path


def _resolve_provider(cfg: HermesConfig) -> Any:
    """The configured ``memory.provider`` instance (``None`` when unset)."""
    # Register the bundled providers (e.g. "markdown") on this runtime path — the
    # agent factory never ran plugin discovery, so the name wasn't registered and
    # this crashed with KeyError. And degrade an unknown provider to noop with a
    # warning rather than crashing the build, as get_provider's docstring promises
    # (a stale config value shouldn't take down chat/verify). (gh #37)
    ensure_builtin_providers()
    provider_name = cfg.memory_provider or ""
    try:
        provider_cls = get_provider(provider_name)
    except KeyError as e:
        log.warning(
            "memory.provider=%r is not registered; falling back to the no-op provider. (%s)",
            provider_name,
            e,
        )
        provider_cls = NoopMemoryProvider
    if cfg.home_override is not None:
        # Its own home (gh #285): a provider that can't keep to it raises here.
        return provider_cls.for_home(cfg.home_override)
    provider = provider_cls() if provider_cls else None
    return provider


def refuse_cron_with_own_home(cfg: HermesConfig) -> None:
    """Raise if ``cronjob`` is wanted by a config with its own home (gh #285).

    Jobs are kept in, and run by, the one daemon of the environment's ``HERMES_HOME``,
    so a job made for one person would be listed to, and run as, everybody.
    """
    if cfg.home_override is not None:
        raise ValueError(
            "the cronjob tool can't be used with a hermes_home set in code: scheduled jobs always live in the "
            "environment's HERMES_HOME, which every agent in this process shares. Leave `cronjob` / "
            "`cron.agent_tool` off, or run one process per person with HERMES_HOME set."
        )


def _open_library(cfg: HermesConfig, sid: str, db_path: Path) -> SkillLibrary:
    """The skill library with its audit log, scanned once so load errors show at build."""
    # Audit log shares the state.db file with the store (separate table).
    # We give every library the audit log so agent skill mutations are
    # automatically recorded; the CLI's `audit rollback` reads from the
    # same table.
    from langstage_hermes.skills.audit import SkillAuditLog

    audit_log = SkillAuditLog(db_path=str(db_path))
    # Thread the disabled-skill config so skills.disabled / skills.platform_disabled
    # actually exclude a skill from the loaded toolset — without config= the filter
    # in SkillLibrary.list() is dead code and the knob is a silent no-op (gh #74).
    dirs, external = skill_search_dirs(cfg)
    library = SkillLibrary(dirs, config=cfg.skills_filter_config(), audit_log=audit_log, external_dirs=external)
    library.set_mutation_context(session_id=sid, source="agent")
    # Scan once, here, so a SKILL.md with broken frontmatter is reported while the
    # agent is being built — before the REPL banner — rather than never. This is the
    # worse half of gh #81: the skill vanishes from the *live agent* with no signal
    # at all, and a user who never runs `skills list` has nothing to go on.
    # SkillLoaderMiddleware re-scans on every model call, so warning from inside the
    # scan would repeat the line for the whole session; warning once from the
    # build path is the one place that is both early and non-repeating.
    library.list()
    for err in library.load_errors:
        log.warning("%s", format_load_error(err))
    return library


def _enabled_toolsets(cfg: HermesConfig) -> set[str]:
    """Toolsets left after ``[agent].disabled_toolsets``; warns about unknown names."""
    enabled = resolve_enabled(
        disabled_toolsets=set(cfg.agent_disabled_toolsets),
        platform=os.getenv("HERMES_PLATFORM", "cli"),
    )
    unknown = unknown_toolsets(cfg.agent_disabled_toolsets)
    if unknown:
        log.warning("agent.disabled_toolsets: unknown toolset(s) %s ignored (see `langstage-hermes tools`)", unknown)
    # With both memory layers off there is nothing for the memory toolset to do:
    # no tool, no guidance, no memory review (gh #228).
    if not enabled_targets(cfg):
        enabled.discard("memory")
    return enabled


def _build_review(
    library: SkillLibrary,
    store: Any,
    aux_model: Any,
    review_tools: list[Any],
    memory_targets: tuple[str, ...] = ("memory", "user"),
) -> tuple[dict[str, Any], Any]:
    """The review subagent spec and its compiled graph (the reflection target)."""
    from langchain.agents import create_agent

    review_subagent = build_review_subagent(
        library=library, store=store, aux_model=aux_model, tools=review_tools, memory_targets=memory_targets
    )
    # Compile it once and use the same graph for both ways a review can run:
    # ReflectionMiddleware runs it itself when a review is due (gh #179: before,
    # nothing passed it a graph, so a due review was dropped), and the model can
    # still ask for it with `task(subagent_type="review")`.
    review_graph = create_agent(
        review_subagent["model"],
        system_prompt=review_subagent["system_prompt"],
        tools=review_subagent["tools"],
        name=review_subagent["name"],
    )
    return review_subagent, review_graph


def create_hermes_agent(
    config: HermesConfig | None = None,
    *,
    workspace: str | Path | None = None,
    session_id: str | None = None,
    extra_middleware: list[Any] | None = None,
    backend: Any = None,
    model: Any = None,
    aux_model: Any = None,
) -> Any:
    """Build a fresh Hermes agent graph.

    Args:
        config: Resolved configuration; defaults to ``HermesConfig.resolve()``.
            ``HermesConfig.resolve(overrides={"hermes_home": ...})`` gives this agent
            a home of its own (gh #285). The workspace is separate from the home.
        workspace: Filesystem root for the file toolset; defaults to ``cwd``.
            Ignored when ``backend`` is supplied — the backend owns its own
            root.
        session_id: Optional session id; auto-generated UUID if not provided.
        extra_middleware: Additional middleware appended after the standard
            stack — useful for hosts that want to inject tracing or auth.
        backend: Optional ``BackendProtocol`` instance to use for filesystem
            and exec tools (and the review subagent). When ``None`` (default),
            a local :class:`~deepagents.backends.filesystem.FilesystemBackend`
            rooted at ``workspace`` is constructed. Pass a
            :class:`~deepagents.backends.protocol.SandboxBackendProtocol`
            implementation (e.g. the Harbor adapter in
            ``examples/terminal_bench.py``) to run hermes against a remote
            sandbox.
        model: Optional ``langchain_core.language_models.BaseChatModel``
            instance to use as the main model. When supplied, overrides
            ``config.model_default`` and bypasses ``init_chat_model``. Use
            this for bring-your-own-model setups that ``init_chat_model``'s
            ``provider:name`` string can't express cleanly —
            ``AzureChatOpenAI``, ``ChatBedrock``, an OpenAI-compatible
            proxy with a custom ``base_url``, etc. The instance is used
            as-is (no rewrapping); responsibility for credentials,
            ``cache_control`` headers, retry config, etc. stays with the
            caller.
        aux_model: Same as ``model`` but for the auxiliary model the
            reflection subagent and the compression summariser use.
            Defaults to ``model`` if ``model`` is set and ``aux_model`` is
            not; otherwise falls back to ``config.model_aux`` via
            ``init_chat_model``.

    Returns:
        A compiled LangGraph ``CompiledStateGraph`` ready for ``.invoke()`` /
        ``.stream()``. The graph carries an in-memory checkpointer and an FTS5
        store rooted at ``<HERMES_HOME>/state.db``.
    """
    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver

    cfg = config or HermesConfig.resolve()
    sid = session_id or f"sess-{uuid.uuid4().hex[:12]}"
    # An explicit workspace wins; otherwise fall back to the shared source of truth
    # (ADR 0005) rather than raw cwd — so a caller that ran apply_workspace() (the
    # chat path does) gets the resolved --workspace/toml/env root, not the launch
    # dir. workspace_root() itself falls back to cwd when nothing was applied, so a
    # standalone create_hermes_agent() is unchanged.
    ws = Path(workspace).resolve() if workspace else workspace_root()

    # ── shared resources ─────────────────────────────────────────────────
    store, db_path = _open_store(cfg)
    library = _open_library(cfg, sid, db_path)

    # Bring-your-own-model: caller-supplied instances bypass init_chat_model
    # entirely so Azure / Bedrock / OpenAI-compatible proxies / anything
    # whose config doesn't fit the `provider:name` string format works
    # without forcing the user to wrap it. Default behaviour (None,None)
    # is unchanged — string-driven init via cfg.model_default / model_aux.
    init_main = functools.partial(_init_chat_model, **main_model_kwargs(cfg))
    main_model = model if model is not None else init_main(cfg.model_default)
    if aux_model is not None:
        pass  # caller supplied it explicitly
    elif model is not None:
        # Caller gave a main model but no aux — share it. This matches the
        # string-driven path's behaviour when only `model_default` is set.
        aux_model = main_model
    else:
        aux_model = _init_chat_model(cfg.model_aux) if cfg.model_aux else main_model

    # ── memory provider plugin (single-select) ───────────────────────────
    provider = _resolve_provider(cfg)

    # ── enabled toolsets (after disabled_toolsets filter) ────────────────
    enabled_toolsets = _enabled_toolsets(cfg)

    def _allowed(t: Any) -> bool:
        return tool_allowed(getattr(t, "name", ""), enabled_toolsets)

    # ── tools (kept as a flat list; deepagents'/langchain's create_agent merges from middleware too) ──
    skill_tools = make_skill_tools(library, store=store)
    session_search_tool = make_session_search_tool(store, current_session_id_getter=lambda: sid)
    # FilesystemBackend tools come in via the FilesystemMiddleware (below).
    tools: list[Any] = [t for t in (*skill_tools, session_search_tool) if _allowed(t)]

    # `cronjob` is opt-in (`[cron] agent_tool = true`) and gated: the actions that
    # start or restart unattended runs pause for the user's approval (see
    # cron/tool.py). A disabled `cronjob` toolset still wins, which is how a cron
    # run's own agent never gets it (scheduler._CRON_ALWAYS_STRIPPED).
    interrupt_on: dict[str, Any] = {}
    if cfg.cron_agent_tool and "cronjob" in enabled_toolsets:
        from langstage_hermes.cron.tool import cronjob, cronjob_interrupt_config

        refuse_cron_with_own_home(cfg)
        tools.append(cronjob)
        interrupt_on["cronjob"] = cronjob_interrupt_config()

    # ── deepagents middleware (filesystem + subagents + todos) ───────────
    from deepagents.backends.filesystem import FilesystemBackend
    from deepagents.middleware.filesystem import FilesystemMiddleware
    from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
    from deepagents.middleware.subagents import SubAgentMiddleware
    from langchain.agents.middleware import HumanInTheLoopMiddleware, TodoListMiddleware

    if backend is not None:
        # External sandbox backend (e.g. Harbor proxy) — paths are real and
        # the host has full control. virtual_mode/root_dir semantics belong
        # to the supplied backend, not us.
        fs_backend = backend
    else:
        # virtual_mode=True keeps the file tools inside the workspace: their `/`
        # is `ws` and `..` is refused. The system prompt says so (virtual_files
        # below), and WorkspacePathMiddleware maps a host path inside `ws` to its
        # `/` path, so a model that uses the host path anyway writes
        # `<ws>/answer.txt`, not a nested `<ws>/<ws-path>/answer.txt` (gh #177).
        fs_backend = FilesystemBackend(root_dir=str(ws), virtual_mode=True)
    fs_middleware = FilesystemMiddleware(backend=fs_backend)
    path_middleware: list[Any] = []
    if backend is None:
        path_middleware.append(WorkspacePathMiddleware(workspace_root=ws, tool_names=[t.name for t in fs_middleware.tools]))

    # ── review subagent (reflection target) ──────────────────────────────
    # Wire the memory + skill_manage tools so the review fork can actually
    # write — without these, the subagent runs but has no way to act on its
    # conclusions, and the closed loop never closes.
    _memory_mw_for_tools = MemoryToolMiddleware.from_config(cfg)
    # A disabled toolset is off for the review fork too, or it would write what the agent can't.
    review_tools = [t for t in (*skill_tools, *_memory_mw_for_tools.tools) if _allowed(t)]
    # The review asks only for what the memory layers that are on keep (gh #228).
    memory_targets = enabled_targets(cfg) if "memory" in enabled_toolsets else ()
    review_subagent, review_graph = _build_review(library, store, aux_model, review_tools, memory_targets)

    # ── compose the middleware stack (SPEC §4 order) ─────────────────────
    # Note: deepagents inserts TodoList + Filesystem + SubAgent earlier in
    # its own create_deep_agent; we do it ourselves to control ordering.
    middleware: list[Any] = [
        # PluginEventBus is OUTERMOST so plugin hooks see the unmodified
        # request and the final response (per its module docstring).
        PluginEventBus(),
        # Budget next — it can short-circuit before anything else runs.
        IterationBudgetMiddleware(max_iterations=cfg.agent_max_iterations),
        # Prompt assembly owns the system prompt (outermost wrap so the
        # skill loader's mutation lands on top of the assembled prompt).
        PromptAssemblyMiddleware(
            enabled_toolsets=list(enabled_toolsets),
            platform=os.getenv("HERMES_PLATFORM", "cli"),
            workspace_root=ws,
            virtual_files=backend is None,
            memory_targets=memory_targets,
            home=cfg.home_override,
        ),
        SkillLoaderMiddleware(library, home=cfg.home_override),
        # Memory snapshot loader / writer.
        # memory.memory_enabled / user_profile_enabled gate each layer (gh #228).
        MemoryToolMiddleware.from_config(cfg),
        # `memory.provider` (e.g. markdown notes) reaches the model as `memory_recall` (gh #257).
        *([ProviderRecallMiddleware(provider, session_id=sid)] if wants_recall(provider) else []),
        # FTS5 recorder — writes every turn to the SQLite store.
        HermesStateRecorderMiddleware(store=store),
        # Reflection — counts tool calls, spawns review subagent on threshold.
        ReflectionMiddleware(
            skill_nudge_interval=cfg.skills_creation_nudge_interval,
            memory_nudge_interval=cfg.memory_nudge_interval,
            memory_toolset_enabled="memory" in enabled_toolsets,
            memory_targets=memory_targets,
            library=library,
            store=store,
            model=main_model,
            aux_model=aux_model,
            review_graph=review_graph,
        ),
        # Curator — runs on session start if idle gates open.
        CuratorMiddleware(
            library,
            store,
            interval_hours=cfg.curator_interval_hours,
            min_idle_hours=cfg.curator_min_idle_hours,
            stale_days=cfg.curator_stale_after_days,
            archive_days=cfg.curator_archive_after_days,
            enabled=cfg.curator_enabled,
            home=cfg.home_override,
        ),
        # Deepagents built-ins. Todo and delegation are left out whole when their
        # toolset is disabled, so the prompt doesn't describe a tool that isn't there.
        *([TodoListMiddleware()] if "todo" in enabled_toolsets else []),
        *path_middleware,
        fs_middleware,
        *(
            [
                SubAgentMiddleware(
                    backend=fs_backend,
                    subagents=[
                        {
                            "name": review_subagent["name"],
                            "description": review_subagent["description"],
                            "runnable": review_graph,
                        }
                    ],
                )
            ]
            if "delegation" in enabled_toolsets
            else []
        ),
        # Compression near the end so it sees the fully-assembled prompt + state.
        # `compression.enabled = false` leaves it out (gh #269).
        *(
            [
                HermesCompressionMiddleware(
                    model=main_model,
                    aux_model=aux_model,
                    threshold_percent=cfg.compression_threshold,
                    protect_first_n=cfg.compression_protect_first_n,
                    protect_last_n=cfg.compression_protect_last_n,
                    summary_target_ratio=cfg.compression_target_ratio,
                    abort_on_summary_failure=cfg.compression_abort_on_summary_failure,
                    context_length=compression_context_length(cfg),
                )
            ]
            if cfg.compression_enabled
            else []
        ),
        # `/model` in chat: swap the main model for the rest of the session (gh #193).
        # Outside the caching middleware so cache headers match the model that runs.
        ModelOverrideMiddleware(None if model is not None else cfg.model_default, init_main),
        # Caching wraps the actual model call — must be near the inner edge.
        AnthropicCachingS3Middleware(ttl="5m"),
        # PatchToolCalls fixes orphaned tool_call ids after interrupted runs.
        PatchToolCallsMiddleware(),
    ]

    # Optional human-in-the-loop (only added if any tool is gated).
    # Hosts can gate more tools via LANGSTAGE_HERMES_INTERRUPT_ON (CSV of tool names);
    # a name listed there is gated on every call, which for `cronjob` is stricter
    # than its per-action default.
    interrupt_csv = os.getenv("LANGSTAGE_HERMES_INTERRUPT_ON") or os.getenv("DEEPAGENT_HERMES_INTERRUPT_ON", "")
    interrupt_on.update({name.strip(): True for name in interrupt_csv.split(",") if name.strip()})
    if interrupt_on:
        middleware.append(HumanInTheLoopMiddleware(interrupt_on=interrupt_on))

    if extra_middleware:
        middleware.extend(extra_middleware)

    # `[agent].disabled_toolsets` is enforced here, at build time (SPEC §11.3):
    # a disabled toolset's tools are never bound, so the model can't see or call
    # them. Before, only the prompt changed and every tool still ran (gh #197).
    # The caller's own middleware is filtered on a shallow copy: the instance may be
    # reused for another build with a different disabled set, so it must keep its tools.
    callers = {id(mw) for mw in extra_middleware or ()}
    for i, mw in enumerate(middleware):
        mw_tools = getattr(mw, "tools", None)
        if mw_tools and not all(_allowed(t) for t in mw_tools):
            target = middleware[i] = copy.copy(mw) if id(mw) in callers else mw
            target.tools = [t for t in mw_tools if _allowed(t)]

    # ── checkpointer ─────────────────────────────────────────────────────
    # In-memory, NOT the sync SqliteSaver: since langstage-core 1.0 (ADR 0003) the
    # host renders every turn through the in-process AG-UI adapter, which drives the
    # graph *asynchronously*. ``SqliteSaver`` has no async methods ("SqliteSaver
    # does not support async methods"), so it crashed chat on the first message
    # (gh #43). hermes' turn loop drives the graph from a sync REPL on its own
    # event loop (``agui_stream.stream_frames_sync``), which also rules out a
    # loop-bound ``AsyncSqliteSaver`` shared with other callers. ``InMemorySaver`` is async-safe and
    # loop-agnostic, and persists conversation/interrupt state across turns within a
    # chat session. (Durable cross-restart checkpointing is a follow-up; hermes'
    # substantive memory lives in its own FTS5 store + memory snapshots, not the
    # LangGraph checkpointer.)
    checkpointer = InMemorySaver()

    # ── compile ──────────────────────────────────────────────────────────
    # System prompt is set by PromptAssemblyMiddleware via wrap_model_call,
    # so we pass an empty string here — the middleware will replace it.
    compiled = create_agent(
        main_model,
        system_prompt="",
        tools=tools,
        middleware=middleware,
        checkpointer=checkpointer,
        store=store,
    ).with_config({"recursion_limit": 1000, "configurable": {"thread_id": sid}})

    # Attach references the hosts may want to introspect.
    compiled.langstage_hermes_config = cfg  # type: ignore[attr-defined]
    # deepagents gives the model `execute` only with a sandbox backend; /toolsets reads this (gh #251).
    compiled.langstage_hermes_has_shell = backend_has_shell(fs_backend)  # type: ignore[attr-defined]
    compiled.langstage_hermes_session_id = sid  # type: ignore[attr-defined]
    compiled.langstage_hermes_store = store  # type: ignore[attr-defined]
    compiled.langstage_hermes_library = library  # type: ignore[attr-defined]
    compiled.langstage_hermes_provider = provider  # type: ignore[attr-defined]

    return compiled


# ── module-level lazy graph for host adoption ────────────────────────────


_graph: Any = None


def __getattr__(name: str) -> Any:
    """Lazy ``graph`` instantiation so ``import langstage_hermes.agent`` is cheap.

    Hosts using ``DEEPAGENT_AGENT_SPEC=langstage_hermes.agent:graph`` will
    trigger the build on first attribute access.
    """
    global _graph
    if name == "graph":
        if _graph is None:
            _graph = create_hermes_agent()
        return _graph
    raise AttributeError(f"module 'langstage_hermes.agent' has no attribute {name!r}")
