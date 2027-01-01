"""Experimental in-process AG-UI render path for the hermes chat cli.

ADR 0002/0003: drive the agent through the official ``ag-ui-langgraph`` adapter
in-process (no web server) and map AG-UI events onto ``event_to_dict``-shaped
frames via the core's ``agui.iter_event_frames`` — the same wire the cli already
renders. hermes' four tool-result extractors ride the core's ``extractors=`` param,
so the skill / memory / compression callouts surface as ``extraction`` frames.

(Those extractors were previously defined but never registered — a bare
``StreamParser()`` ran the legacy path — so the callouts were dead code. Wiring
them here makes them fire for the first time.)

hermes' agent takes a richer input than plain messages (session_id, model_override,
iteration_budget_remaining); those ride ``iter_event_frames(state=...)``, which the
adapter forwards into the graph input.

Requires the ``agui`` extra::

    pip install "langstage-hermes[agui]"
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

_IMPORT_HINT = 'the AG-UI path needs the agui extra: pip install "langstage-hermes[agui]"'


def ensure_agui_available() -> None:
    """Raise a clean, actionable error if the AG-UI adapter isn't installed."""
    try:
        import ag_ui_langgraph  # noqa: F401
        from langstage_core.agui import iter_event_frames  # noqa: F401
    except ImportError as e:  # pragma: no cover - only without the extra
        raise RuntimeError(_IMPORT_HINT) from e


def build_session_agent(graph: Any, *, name: str = "langstage-hermes") -> Any:
    """Wrap the graph once (checkpointer attached by the core bridge).

    Forward the graph's baked-in ``RunnableConfig`` to the AG-UI adapter. hermes
    compiles with ``.with_config(recursion_limit=1000)`` because its multi-middleware
    graph burns well past the default 25 super-steps per turn; the AG-UI adapter
    builds its own run config and drops the graph's ``.with_config`` value, so a
    normal tool-using turn otherwise dies with "Recursion limit of 25 reached"."""
    ensure_agui_available()
    from langstage_core.agui import build_agent

    config = getattr(graph, "config", None) or None
    return build_agent(graph, name=name, config=config)


def _extractors() -> list:
    from langstage_hermes.extractors import ALL_EXTRACTORS

    return [cls() for cls in ALL_EXTRACTORS]


_loops = threading.local()


def _session_loop() -> asyncio.AbstractEventLoop:
    """One event loop per thread, reused by every turn of a chat session.

    A fresh loop per turn, closed afterwards, broke every other turn on the
    ``openai:*`` path with "RuntimeError: Event loop is closed": the provider SDK's
    shared async HTTP client keeps pooled keep-alive connections bound to the loop
    that opened them, so the next turn's request tripped over the dead loop and
    only the turn after that (with the stale connections dropped) worked.
    """
    loop = getattr(_loops, "loop", None)
    if loop is None or loop.is_closed():
        loop = _loops.loop = asyncio.new_event_loop()
    return loop


def stream_frames_sync(agent, message: str, thread_id: str, *, state=None, resume=None):
    """Sync bridge: pump ``iter_event_frames`` (with hermes' extractors wired) one
    frame at a time on the session's event loop, keeping rendering lazy."""
    from langstage_core.agui import iter_event_frames

    loop = _session_loop()
    agen = iter_event_frames(agent, message, thread_id, extractors=_extractors(), state=state, resume=resume)
    step: asyncio.Future | None = None
    try:
        while True:
            step = asyncio.ensure_future(agen.__anext__(), loop=loop)
            try:
                yield loop.run_until_complete(step)
            except StopAsyncIteration:
                break
    finally:
        # A consumer that stops early (an error frame, Ctrl-C) still lets the
        # generator clean up on the loop it ran on.
        if not loop.is_closed() and not loop.is_running():
            if step is not None and not step.done():
                # Ctrl-C leaves the loop, not the turn: the step stayed on it, and the
                # next message's turn ran it to the end, tool calls included (gh #288).
                step.cancel()
                loop.run_until_complete(asyncio.gather(step, return_exceptions=True))
            loop.run_until_complete(agen.aclose())
