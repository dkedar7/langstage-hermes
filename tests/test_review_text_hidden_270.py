"""The reflection review's own text never shows as part of the reply (gh #270).

The review runs inside the parent turn (``ReflectionMiddleware.after_agent``), so its
model's text reached the same AG-UI stream and was printed after the answer:
"Sure, here is my answer.Nothing to save." The compression summary leaked the same
way. Both now run tagged ``emit-messages: False``. The review's tool calls still
stream, so its ``◆ skill created`` callout still shows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("ag_ui_langgraph")

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from langstage_hermes import HermesConfig, create_hermes_agent
from langstage_hermes.agui_stream import build_session_agent, stream_frames_sync
from langstage_hermes.demo import DEMO_SKILL_NAME, DemoReviewModel, _close_agent_resources


class _Streaming(GenericFakeChatModel):
    """Streams its reply token by token, as a real provider does (a non-streaming
    fake never produced the leak: its text reached the user only via the state)."""

    def bind_tools(self, tools: Any, **kw: Any) -> Any:
        return self


def _says(text: str) -> _Streaming:
    return _Streaming(messages=iter([AIMessage(content=text)] * 20))


def _turn(home: Path, aux: Any, *, sid: str, text: str = "question", **overrides: Any) -> list[dict]:
    ws = home / "ws"
    ws.mkdir(exist_ok=True)
    cfg = HermesConfig.resolve(use_toml=False, overrides={"memory_nudge_interval": 1, **overrides})
    agent = create_hermes_agent(cfg, workspace=ws, session_id=sid, model=_says("Sure, here is my answer."), aux_model=aux)
    try:
        session = build_session_agent(agent)
        state = {"session_id": sid, "iteration_budget_remaining": 30}
        return list(stream_frames_sync(session, text, sid, state=state))
    finally:
        _close_agent_resources(agent)


def _reply(frames: list[dict]) -> str:
    return "".join(f.get("content", "") for f in frames if f.get("type") == "content")


def test_nothing_to_save_is_not_part_of_the_reply(tmp_hermes_home: Path):
    frames = _turn(tmp_hermes_home, _says("Nothing to save."), sid="r270a")
    assert _reply(frames) == "Sure, here is my answer."


def test_review_callout_still_shows(tmp_hermes_home: Path):
    frames = _turn(tmp_hermes_home, DemoReviewModel(), sid="r270b")
    assert _reply(frames) == "Sure, here is my answer."
    skill_events = [f for f in frames if f.get("type") == "extraction" and f.get("extracted_type") == "skill_event"]
    assert any(f["data"].get("name") == DEMO_SKILL_NAME for f in skill_events), [f.get("type") for f in frames]


def test_compression_summary_is_not_part_of_the_reply(tmp_hermes_home: Path):
    long = " ".join(["word"] * 3000)
    frames = _turn(
        tmp_hermes_home,
        _says("SECRET SUMMARY TEXT"),
        sid="r270c",
        text=long,
        memory_nudge_interval=100,
        model_context_length=2000,
        compression_protect_first_n=0,
        compression_protect_last_n=0,
    )
    assert "SECRET SUMMARY TEXT" not in _reply(frames)


def test_review_input_shape_unchanged():
    """The review still gets the conversation plus its prompt (sanity for the config arg)."""
    from langstage_hermes.reflection import ReflectionMiddleware

    calls: list[tuple[Any, Any]] = []

    class G:
        def invoke(self, inp: Any, config: Any = None) -> dict:
            calls.append((inp, config))
            return {}

    mw = ReflectionMiddleware(library=None, store=None, model=None, review_graph=G())
    mw.after_agent({"messages": [HumanMessage("hi")], "pending_review_kind": "memory"})
    ((inp, config),) = calls
    assert isinstance(inp["messages"][-1], HumanMessage)
    assert config == {"metadata": {"emit-messages": False}}
