"""``SkillLoaderMiddleware`` — appends the skills block to the system prompt.

Per SPEC §5 the prompt-assembly module owns the *full* system prompt. This
middleware only contributes its slice: the rendered skills index plus the
bodies of any skills the model has already loaded via ``skill_view`` (named in
``state["loaded_skill_bodies"]`` per SPEC §10.4, with the text read from the library
on each call, so a patched or deleted skill is never sent as it was; gh #276).

We override ``wrap_model_call`` instead of using ``@dynamic_prompt`` because
``@dynamic_prompt`` *replaces* the system prompt — we want to *append* to
whatever the upstream ``PromptAssemblyMiddleware`` produced.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, NotRequired

from langchain.agents.middleware.types import AgentMiddleware, AgentState, ModelRequest

from langstage_hermes.skills.library import SkillLibrary
from langstage_hermes.skills.prompt import build_skills_system_prompt, snapshot_path

logger = logging.getLogger(__name__)

__all__ = ["SkillLoaderMiddleware"]


_BANNER = "## Loaded skills"


def _union_active_skills(a: list[str] | None, b: list[str] | None) -> list[str]:
    seen: dict[str, None] = {}
    for src in (a or []), (b or []):
        for name in src:
            seen.setdefault(name, None)
    return list(seen.keys())


def _merge_loaded_bodies(a: dict[str, str] | None, b: dict[str, str] | None) -> dict[str, str]:
    return {**(a or {}), **(b or {})}


class _SkillLoaderStateExt(AgentState):
    """Declare ``active_skills`` + ``loaded_skill_bodies`` on the merged graph
    state schema so the ``skill_view`` tool's state updates persist.

    Reducer-annotated so parallel ``skill_view`` calls from different
    middleware paths in the same superstep accumulate rather than crash.
    """

    active_skills: NotRequired[Annotated[list[str], _union_active_skills]]
    loaded_skill_bodies: NotRequired[Annotated[dict[str, str], _merge_loaded_bodies]]


class SkillLoaderMiddleware(AgentMiddleware):
    """Inject the skills index + any loaded skill bodies into the system prompt.

    The skills block is appended to ``request.system_prompt`` (or its
    SystemMessage equivalent) on every model call. The names in
    ``state["loaded_skill_bodies"]`` (populated by the ``skill_view`` tool — see
    ``tools.py``) say which skills to pin, so a viewed skill persists in context for
    the rest of the session without re-emitting through tool results. The text comes
    from the library: the skill may have changed since it was viewed, by the agent, the
    reflection review or the user (gh #276).
    """

    state_schema = _SkillLoaderStateExt

    def __init__(self, library: SkillLibrary, *, tools: list[Any] | None = None, home: Path | None = None) -> None:
        super().__init__()
        self.library = library
        # Where the rendered index is cached: the config's own home (gh #285), else the environment's.
        self._cache_path = snapshot_path(home) if home is not None else None
        # The skill tools (skills_list / skill_view / skill_manage). create_hermes_agent
        # binds them itself; hermes_middleware() hands them over here so a host's
        # create_agent picks them up from the middleware.
        if tools is not None:
            self.tools = list(tools)

    # ------------------------------------------------------------------
    # AgentMiddleware hooks
    # ------------------------------------------------------------------

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Any],
    ) -> Any:
        """Append the skills block to the system prompt for this call."""
        addition = self._build_addition(request)
        if addition:
            base = request.system_prompt or ""
            joined = (base + "\n\n" + addition).strip() if base else addition
            request = request.override(system_prompt=joined)
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Any],
    ) -> Any:
        """Async mirror of :meth:`wrap_model_call`. The skills block is built
        synchronously (local library + state), so only the handler is awaited.
        Required because the AG-UI host drives the graph via ``astream`` since
        langstage-core 1.0 (ADR 0003) — without it, chat crashed on the first
        message with "Asynchronous implementation of awrap_model_call is not
        available"."""
        addition = self._build_addition(request)
        if addition:
            base = request.system_prompt or ""
            joined = (base + "\n\n" + addition).strip() if base else addition
            request = request.override(system_prompt=joined)
        return await handler(request)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_addition(self, request: ModelRequest) -> str:
        """Return the skills block + loaded bodies, or empty string."""
        try:
            skills_block = build_skills_system_prompt(self.library, cache_path=self._cache_path)
        except Exception:
            logger.exception("failed to build skills system prompt; skipping")
            skills_block = ""

        loaded_bodies = self._current_bodies(self._loaded_bodies(request))
        loaded_block = self._render_loaded(loaded_bodies)

        parts = [p for p in (skills_block, loaded_block) if p]
        return "\n\n".join(parts)

    def _current_bodies(self, viewed: dict[str, str]) -> dict[str, str]:
        """The viewed skills with their text as it is on disk now (gh #276).

        A skill that is gone (deleted, archived, disabled) is left out. One whose
        SKILL.md can't be parsed right now keeps the text it was viewed with.
        """
        if not viewed:
            return {}
        try:
            current = {skill.name: skill.body for skill in self.library.list()}
            unreadable = {err.parent_name for err in self.library.load_errors}
        except Exception:
            logger.exception("failed to re-read loaded skills; using the text they were viewed with")
            return viewed
        bodies = {}
        for name, text in viewed.items():
            if name in current:
                bodies[name] = current[name]
            elif name in unreadable:
                bodies[name] = text
        return bodies

    @staticmethod
    def _loaded_bodies(request: ModelRequest) -> dict[str, str]:
        state = getattr(request, "state", None) or {}
        bodies = state.get("loaded_skill_bodies") if isinstance(state, dict) else None
        if not isinstance(bodies, dict):
            return {}
        # Defensive: cast values to str so a corrupt state entry can't blow up rendering.
        return {str(k): str(v) for k, v in bodies.items() if v}

    @staticmethod
    def _render_loaded(bodies: dict[str, str]) -> str:
        if not bodies:
            return ""
        chunks: list[str] = [_BANNER]
        for name in sorted(bodies):
            body = bodies[name].strip()
            chunks.append(f'<skill name="{name}">\n{body}\n</skill>')
        return "\n\n".join(chunks)
