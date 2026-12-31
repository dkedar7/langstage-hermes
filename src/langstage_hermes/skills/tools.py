"""``skills_list``, ``skill_view``, ``skill_manage`` tool implementations.

These are exposed as a small factory because each tool needs to close over
a :class:`SkillLibrary` instance — building them at module-import time would
hard-wire a particular library.

The tools return :class:`Command` instances when they need to update agent
state (notably ``skill_view`` which records the loaded body and
``skill_manage`` which resets ``iters_since_skill`` per SPEC §10.5).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated, Any, Literal

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from langstage_hermes.skills.library import ExternalSkillError, SkillLibrary
from langstage_hermes.skills.prompt import clear_prompt_cache
from langstage_hermes.skills.validator import validate as validate_frontmatter

logger = logging.getLogger(__name__)

__all__ = ["make_skill_tools", "skill_manage", "skill_view", "skills_list"]


# ---------------------------------------------------------------------------
# Module-level default-library tools (importable directly for tests/docs)
# ---------------------------------------------------------------------------


def _default_library() -> SkillLibrary:
    """Lazily build a default library so importing this module is cheap.

    Threads the resolved disabled-skill config so the module-level
    ``skills_list`` / ``skill_view`` tools honor skills.disabled /
    skills.platform_disabled rather than treating them as no-ops (gh #74).
    The agent runtime uses ``make_skill_tools`` with an already-configured
    library; this keeps the standalone tools consistent with it.
    """
    from langstage_hermes.config import HermesConfig

    return SkillLibrary(config=HermesConfig.resolve().skills_filter_config())


@tool
def skills_list(query: str = "", category: str = "") -> str:
    """List available skills as a markdown table.

    Args:
        query: Substring filter — matches against name OR description (case-insensitive).
        category: Restrict to a single category.

    Returns the table as markdown; the agent can scan it and pick a skill to
    ``skill_view``.
    """
    return _render_list(_default_library(), query=query, category=category)


@tool
def skill_view(
    name: str,
    file_path: str = "",
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
) -> Command:
    """Load the full SKILL.md body for ``name`` and pin it into session context.

    The body is appended to ``state.loaded_skill_bodies[name]`` so the next
    ``wrap_model_call`` injects it into the system prompt (see
    ``SkillLoaderMiddleware``). Returns a ``Command`` so the state update is
    applied atomically with the tool result. The result lists the skill's support
    files; pass one as ``file_path`` (e.g. ``references/template.md``) to read it.
    """
    return _skill_view_impl(_default_library(), name=name, file_path=file_path, tool_call_id=tool_call_id)


@tool
def skill_manage(
    action: Literal["create", "patch", "write_file", "delete", "pin", "unpin"],
    name: str,
    description: str = "",
    body: str = "",
    category: str = "",
    old_str: str = "",
    new_str: str = "",
    frontmatter_data: dict[str, Any] | None = None,
    file_path: str = "",
    path: str = "",
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
    state: Annotated[Any, InjectedState] = None,
) -> Command:
    """Curate the skill library.

    Actions:
      - ``create``: create a new skill. Requires ``description`` + ``body``;
        optional ``category`` (one directory name, e.g. ``data-science``).
      - ``patch``: in-place edit. Requires ``old_str`` + ``new_str``.
      - ``write_file``: overwrite the SKILL.md whole. Requires ``frontmatter_data``
        + ``body``. With ``file_path`` (e.g. ``references/checklist.md``), write that
        support file instead, under ``references/``, ``templates/``, ``scripts/`` or
        ``assets/``; SKILL.md is left alone.
      - ``delete``: archive (not rm) the skill.
      - ``pin`` / ``unpin``: toggle ``metadata.hermes.pinned``.

    On any successful action, resets ``state["iters_since_skill"]`` to 0
    (SPEC §10.5).
    """
    return _skill_manage_impl(
        _default_library(),
        action=action,
        name=name,
        description=description,
        body=body,
        category=category,
        old_str=old_str,
        new_str=new_str,
        frontmatter_data=frontmatter_data,
        file_path=file_path or path,
        tool_call_id=tool_call_id,
        session_id=_state_session_id(state),
    )


# ---------------------------------------------------------------------------
# Factory that closes over an explicit library
# ---------------------------------------------------------------------------


def make_skill_tools(library: SkillLibrary, *, store: Any = None) -> list[BaseTool]:
    """Build the three tools bound to a specific library.

    Use this in the agent factory so the same library instance backs both the
    middleware (which renders the index) and the tools (which mutate it).

    ``store`` (the agent's ``SqliteFtsStore``) is where ``skill_view`` /
    ``skill_manage`` stamp ``skill_last_used:<name>`` — the usage signal the
    curator's inactivity lifecycle reads (gh #141). Omit it for read-only callers.
    """

    @tool("skills_list")
    def _skills_list(query: str = "", category: str = "") -> str:
        """List available skills as a markdown table.

        Args:
            query: Substring filter — matches against name OR description.
            category: Restrict to a single category.
        """
        return _render_list(library, query=query, category=category)

    @tool("skill_view")
    def _skill_view(
        name: str,
        file_path: str = "",
        tool_call_id: Annotated[str, InjectedToolCallId] = "",
    ) -> Command:
        """Load the full SKILL.md body for ``name`` and pin it into session context.

        The result lists the skill's support files (``references/``, ``templates/``,
        ``scripts/``, ``assets/``).

        Args:
            name: The skill name (as reported by ``skills_list``).
            file_path: A support file to read instead, relative to the skill's
                directory, e.g. ``references/template.md``.
        """
        return _skill_view_impl(library, name=name, file_path=file_path, tool_call_id=tool_call_id, store=store)

    @tool("skill_manage")
    def _skill_manage(
        action: Literal["create", "patch", "write_file", "delete", "pin", "unpin"],
        name: str,
        description: str = "",
        body: str = "",
        category: str = "",
        old_str: str = "",
        new_str: str = "",
        frontmatter_data: dict[str, Any] | None = None,
        file_path: str = "",
        path: str = "",
        tool_call_id: Annotated[str, InjectedToolCallId] = "",
        state: Annotated[Any, InjectedState] = None,
    ) -> Command:
        """Curate the skill library (create/patch/write_file/delete/pin/unpin).

        ``category`` (create only) is one directory name, e.g. ``data-science``.
        ``write_file`` overwrites SKILL.md (``frontmatter_data`` + ``body``); with
        ``file_path`` (e.g. ``references/checklist.md``) it writes that support file
        from ``body`` instead, under references/, templates/, scripts/ or assets/.
        """
        return _skill_manage_impl(
            library,
            action=action,
            name=name,
            description=description,
            body=body,
            category=category,
            old_str=old_str,
            new_str=new_str,
            frontmatter_data=frontmatter_data,
            file_path=file_path or path,
            tool_call_id=tool_call_id,
            store=store,
            session_id=_state_session_id(state),
        )

    return [_skills_list, _skill_view, _skill_manage]


# ---------------------------------------------------------------------------
# Implementations (no decorator coupling)
# ---------------------------------------------------------------------------


def _render_list(library: SkillLibrary, *, query: str, category: str) -> str:
    """Filter + render skills as a markdown table."""
    skills = library.list()

    if category:
        skills = [s for s in skills if (s.category or "") == category]

    if query:
        q = query.lower()
        skills = [s for s in skills if q in s.name.lower() or q in s.description.lower()]

    if not skills:
        return "_No skills match._"

    lines = [
        "| name | category | description |",
        "| --- | --- | --- |",
    ]
    for s in skills:
        desc = s.description.replace("|", "\\|").replace("\n", " ").strip()
        lines.append(f"| {s.name} | {s.category or ''} | {desc} |")
    return "\n".join(lines)


def _record_use(store: Any, name: str) -> None:
    """Stamp ``skill_last_used:<name>`` so the curator sees real usage (gh #141)."""
    if store is None:
        return
    from langstage_hermes.curator import record_skill_use

    record_skill_use(store, name)


def _skill_view_impl(library: SkillLibrary, *, name: str, tool_call_id: str, store: Any = None, file_path: str = "") -> Command:
    """Return a Command that loads the named skill body into state.

    With ``file_path``, return that support file's text instead (gh #273).
    """
    skill = library.get(name)
    if skill is None:
        payload = json.dumps({"success": False, "error": f"skill {name!r} not found"})
        return _command_with_tool_message(payload, tool_call_id=tool_call_id)
    _record_use(store, skill.name)

    if file_path:
        try:
            target = _support_path(skill.directory, file_path, writing=False)
            if not target.is_file():
                raise ValueError(
                    f"{file_path!r} is not a file of skill {skill.name!r}; "
                    f"its support files: {', '.join(_support_files(skill.directory)) or 'none'}"
                )
            text = target.read_text(encoding="utf-8", errors="replace")
        except (ValueError, OSError) as exc:
            payload = json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)
            return _command_with_tool_message(payload, tool_call_id=tool_call_id)
        truncated = len(text) > _MAX_SUPPORT_CHARS
        payload = json.dumps(
            {
                "success": True,
                "name": skill.name,
                "file_path": target.relative_to(skill.directory.resolve()).as_posix(),
                "content": text[:_MAX_SUPPORT_CHARS],
                **({"truncated": True} if truncated else {}),
            },
            ensure_ascii=False,
        )
        return _command_with_tool_message(payload, tool_call_id=tool_call_id)

    body = skill.body
    payload = json.dumps(
        {
            "success": True,
            "name": skill.name,
            "description": skill.description,
            "category": skill.category,
            "path": str(skill.path),
            "content": body,
            # Read one with skill_view(name, file_path=...) (gh #273).
            "support_files": _support_files(skill.directory),
        },
        ensure_ascii=False,
    )

    # Append to loaded_skill_bodies; track active_skills append.
    update: dict[str, Any] = {
        "loaded_skill_bodies": {skill.name: body},
        "active_skills": [skill.name],
    }
    return _command_with_tool_message(payload, tool_call_id=tool_call_id, update=update)


def _skill_manage_impl(
    library: SkillLibrary,
    *,
    action: str,
    name: str,
    description: str,
    body: str,
    category: str,
    old_str: str,
    new_str: str,
    frontmatter_data: dict[str, Any] | None,
    tool_call_id: str,
    store: Any = None,
    session_id: str | None = None,
    file_path: str = "",
) -> Command:
    """Implement the five mutation actions and return a state-resetting Command."""
    # Stash provenance so the audit log records who made the change.
    library.set_mutation_context(source="agent", tool_call_id=tool_call_id or None)
    # The run's own session (the recorder puts it in state before the first model
    # call), so the audit row names the session state.db recorded this run under,
    # not the id the library was built with (gh #218). No session in state (a
    # review fork, a host without the recorder) keeps the current attribution.
    with library.mutation_session(session_id):
        return _skill_manage_mutate(
            library,
            action=action,
            name=name,
            description=description,
            body=body,
            category=category,
            old_str=old_str,
            new_str=new_str,
            frontmatter_data=frontmatter_data,
            tool_call_id=tool_call_id,
            store=store,
            file_path=file_path,
        )


def _state_session_id(state: Any) -> str | None:
    """The run's ``session_id`` from injected graph state, if it has one."""
    if state is None:
        return None
    sid = state.get("session_id") if isinstance(state, dict) else getattr(state, "session_id", None)
    return sid if isinstance(sid, str) and sid else None


def _skill_manage_mutate(
    library: SkillLibrary,
    *,
    action: str,
    name: str,
    description: str,
    body: str,
    category: str,
    old_str: str,
    new_str: str,
    frontmatter_data: dict[str, Any] | None,
    tool_call_id: str,
    store: Any = None,
    file_path: str = "",
) -> Command:
    try:
        if file_path and action != "write_file":
            # A path is only meaningful for write_file; never let it be dropped and
            # the call act on SKILL.md instead (gh #273).
            raise ValueError(f"{action}: 'file_path' is only accepted by write_file")
        if action == "write_file" and file_path:
            path = _action_write_support_file(library, name=name, file_path=file_path, body=body)
            result = {"success": True, "action": action, "name": name, "path": str(path)}
        elif action == "create":
            path = _action_create(library, name=name, description=description, body=body, category=category)
            result = {"success": True, "action": action, "name": name, "path": str(path)}
        elif action == "patch":
            path = _action_patch(library, name=name, old_str=old_str, new_str=new_str)
            result = {"success": True, "action": action, "name": name, "path": str(path)}
        elif action == "write_file":
            path = _action_write_file(library, name=name, frontmatter_data=frontmatter_data or {}, body=body)
            result = {"success": True, "action": action, "name": name, "path": str(path)}
        elif action == "delete":
            archived = library.delete(name)
            if not archived:
                return _command_with_tool_message(
                    json.dumps({"success": False, "error": f"skill {name!r} not found"}),
                    tool_call_id=tool_call_id,
                )
            result = {"success": True, "action": action, "name": name, "archived": True}
        elif action in ("pin", "unpin"):
            path = _action_pin(library, name=name, pinned=(action == "pin"))
            result = {"success": True, "action": action, "name": name, "path": str(path)}
        else:
            return _command_with_tool_message(
                json.dumps({"success": False, "error": f"unknown action {action!r}"}),
                tool_call_id=tool_call_id,
            )
    except Exception as exc:
        if isinstance(exc, ValueError):
            # A refused call (missing field, unknown or read-only skill). The model gets the
            # reason below, so a traceback in the middle of a chat is only noise (gh #271).
            logger.debug("skill_manage action %s refused for %s: %s", action, name, exc)
        else:
            logger.exception("skill_manage action %s failed for %s", action, name)
        return _command_with_tool_message(
            json.dumps({"success": False, "action": action, "error": str(exc)}),
            tool_call_id=tool_call_id,
        )

    # Curating a skill is using it — keep it out of the curator's inactivity
    # lifecycle (gh #141). Not for delete: the skill is gone.
    if action != "delete":
        _record_use(store, name)

    # Successful mutation -> invalidate prompt cache + reset reflection counter.
    clear_prompt_cache()
    update: dict[str, Any] = {"iters_since_skill": 0}
    return _command_with_tool_message(
        json.dumps(result, ensure_ascii=False),
        tool_call_id=tool_call_id,
        update=update,
    )


# ---------------------------------------------------------------------------
# Action helpers
# ---------------------------------------------------------------------------


def _action_create(
    library: SkillLibrary,
    *,
    name: str,
    description: str,
    body: str,
    category: str,
) -> Path:
    if not description:
        raise ValueError("create: 'description' is required")
    if not body:
        raise ValueError("create: 'body' is required")
    fm = {"name": name, "description": description}
    # No audit_action override: library.write labels a genuinely new skill
    # "create" and a re-create over an existing SKILL.md "write_file". Forcing
    # "create" made an overwrite (the reflection loop re-authoring a skill it made
    # in an earlier session, SPEC §9's "update currently-loaded skill") look like
    # a first-time create in `audit log` (gh #148). Overwriting stays allowed:
    # refining existing skills is the loop's normal case.
    return library.write(name, fm, body, category=category or None)


def _action_patch(library: SkillLibrary, *, name: str, old_str: str, new_str: str) -> Path:
    if not old_str:
        raise ValueError("patch: 'old_str' is required")
    skill = library.get(name)
    if skill is None:
        raise ValueError(f"skill {name!r} not found")
    if skill.external_dir is not None:
        # Someone else's checkout (skills.external_dirs): never edit it in place (gh #241).
        raise ExternalSkillError(name, skill.external_dir, verb="patch")
    before_bytes = skill.path.read_bytes()
    full = before_bytes.decode("utf-8")
    if old_str not in full:
        raise ValueError("patch: 'old_str' not found in SKILL.md")
    count = full.count(old_str)
    if count > 1:
        raise ValueError(f"patch: 'old_str' is ambiguous (matched {count} times) — supply more context")
    full = full.replace(old_str, new_str, 1)
    after_bytes = full.encode("utf-8")
    if skill.bundled:
        # Never edit the installed package: copy-on-write into the user dir, whose
        # copy then shadows the bundled one (SPEC §10.2; gh #154). Only after the
        # patch is known to apply, so a failed patch leaves no stray copy.
        skill = library.shadow_bundled(name)
    skill.path.write_bytes(after_bytes)
    library._record_mutation(
        skill_name=name,
        action="patch",
        skill_path=skill.path,
        before_content=before_bytes,
        after_content=after_bytes,
    )
    return skill.path


def _action_write_file(
    library: SkillLibrary,
    *,
    name: str,
    frontmatter_data: dict[str, Any],
    body: str,
) -> Path:
    if not frontmatter_data:
        raise ValueError("write_file: 'frontmatter_data' is required")
    # Use library.write — it validates + handles missing dirs.
    fm = dict(frontmatter_data)
    fm.setdefault("name", name)
    # Preserve the originating dir / category if the skill exists; else default.
    existing = library.get(name)
    if existing is not None and existing.bundled:
        # Copy-on-write, never into the installed package (gh #154). Validate first
        # so a rejected write leaves no stray shadow copy behind.
        errors = validate_frontmatter(fm, parent_dir_name=name)
        if errors:
            raise ValueError(f"SKILL.md frontmatter for {name!r} is invalid:\n- " + "\n- ".join(errors))
        existing = library.shadow_bundled(name)
    category: str | None = None
    target_dir: Path | None = None
    if existing is not None:
        category = existing.category
        # Place under the same search dir
        search_dir = library._find_search_dir_for(existing.path)
        target_dir = search_dir
    return library.write(name, fm, body, category=category, target_dir=target_dir, audit_action="write_file")


#: The support directories of the agentskills.io layout next to SKILL.md.
_SUPPORT_DIRS = ("references", "templates", "scripts", "assets")
_MAX_SUPPORT_CHARS = 100_000
_MAX_LISTED = 100


def _support_files(directory: Path) -> list[str]:
    """The skill's support files, relative to its directory (gh #273)."""
    out: list[str] = []
    for sub in _SUPPORT_DIRS:
        root = directory / sub
        if not root.is_dir():
            continue
        for f in sorted(root.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                out.append(f.relative_to(directory).as_posix())
                if len(out) >= _MAX_LISTED:
                    return out
    return out


def _support_path(directory: Path, file_path: str, *, writing: bool) -> Path:
    """``file_path`` inside the skill's directory, or ValueError.

    Relative only and never outside the directory. A write must land in one of the
    support directories, so it can never replace SKILL.md.
    """
    rel = Path(file_path.replace("\\", "/"))
    if rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise ValueError(f"file_path {file_path!r} must be relative to the skill's directory, e.g. references/notes.md")
    base = directory.resolve()
    target = (base / rel).resolve()
    if base not in target.parents:
        raise ValueError(f"file_path {file_path!r} is outside the skill's directory")
    if writing and target.relative_to(base).parts[0] not in _SUPPORT_DIRS:
        raise ValueError(
            f"write_file: 'file_path' must be under {', '.join(d + '/' for d in _SUPPORT_DIRS)} "
            f"(got {file_path!r}); to change SKILL.md, leave 'file_path' empty"
        )
    return target


def _action_write_support_file(library: SkillLibrary, *, name: str, file_path: str, body: str) -> Path:
    """Write one support file of an existing skill (gh #273)."""
    skill = library.get(name)
    if skill is None:
        raise ValueError(f"skill {name!r} not found")
    if skill.external_dir is not None:
        raise ExternalSkillError(name, skill.external_dir, verb="write_file")
    _support_path(skill.directory, file_path, writing=True)  # refuse before any copy
    if skill.bundled:
        skill = library.shadow_bundled(name)  # copy-on-write (gh #154)
    target = _support_path(skill.directory, file_path, writing=True)
    before = target.read_bytes() if target.exists() else None
    after = body.encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(after)
    library._record_mutation(skill_name=name, action="write_file", skill_path=target, before_content=before, after_content=after)
    return target


def _action_pin(library: SkillLibrary, *, name: str, pinned: bool) -> Path:
    """Set/clear ``metadata.hermes.pinned`` — the one pin writer.

    Shared by the agent's ``skill_manage(pin|unpin)`` and the CLI's ``curator
    pin|unpin`` so the key the curator reads is the key both write (gh #119). A
    legacy top-level ``hermes.pinned`` (written by ``curator pin`` before #119)
    is migrated away so ``unpin`` really unpins.
    """
    skill = library.get(name)
    if skill is None:
        raise ValueError(f"skill {name!r} not found")
    meta = dict(skill.metadata)
    legacy = meta.get("hermes")
    if isinstance(legacy, dict) and "pinned" in legacy:
        legacy = {k: v for k, v in legacy.items() if k != "pinned"}
        if legacy:
            meta["hermes"] = legacy
        else:
            del meta["hermes"]
    nested = dict(meta.get("metadata") or {})
    hermes = dict(nested.get("hermes") or {})
    if pinned:
        hermes["pinned"] = True
    else:
        hermes.pop("pinned", None)
    if hermes:
        nested["hermes"] = hermes
    elif "hermes" in nested:
        del nested["hermes"]
    if nested:
        meta["metadata"] = nested
    elif "metadata" in meta:
        del meta["metadata"]
    # Re-validate + rewrite in place (preserves dir/category), with an audit row.
    return library.update_frontmatter(name, meta, audit_action="pin" if pinned else "unpin")


# ---------------------------------------------------------------------------
# Command helpers
# ---------------------------------------------------------------------------


def _command_with_tool_message(
    content: str,
    *,
    tool_call_id: str,
    update: dict[str, Any] | None = None,
) -> Command:
    """Wrap a tool response in a ``Command`` so we can also patch state.

    LangGraph tool nodes resolve the ``tool_call_id`` automatically when the
    decorator-wrapped function returns a string instead of a ``Command``,
    but as soon as we want to mutate state we need to return a Command and
    attach the ToolMessage ourselves. Tests sometimes invoke these helpers
    without a real tool_call_id; in that case we omit the message and just
    return the state update (so tests can inspect it).
    """
    if not tool_call_id:
        # Tests path: no real tool_call_id wired up.
        payload: dict[str, Any] = {}
        if update:
            payload.update(update)
        payload["__content__"] = content
        return Command(update=payload)

    msg = ToolMessage(content=content, tool_call_id=tool_call_id)
    payload = {"messages": [msg]}
    if update:
        payload.update(update)
    return Command(update=payload)
