"""Auto-compression replaces the history instead of appending to it (gh #267).

``HermesCompressionMiddleware.before_model`` returned ``{"messages": new}``. The
``messages`` key uses LangGraph's ``add_messages`` reducer, which merges by id and
appends, so nothing was removed: the summary landed *after* the user's question as
a ``SystemMessage``, the context kept growing, compression fired again on every
call, and Anthropic refused the request ("multiple non-consecutive system
messages"). These tests run the real agent graph past the threshold, so they see
the state after the reducer, not just the hook's return value.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from langstage_hermes import HermesConfig, create_hermes_agent
from langstage_hermes.compression import SUMMARY_PREFIX, HermesCompressionMiddleware
from langstage_hermes.demo import _close_agent_resources

CALLS: list[tuple[str, list[Any]]] = []


class _Fake(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kw: Any) -> Any:
        return self

    def _generate(self, messages: list[Any], *a: Any, **k: Any) -> Any:
        CALLS.append((self.name or "", list(messages)))
        return super()._generate(messages, *a, **k)


def _fake(name: str) -> _Fake:
    return _Fake(name=name, messages=iter([AIMessage(f"{name} reply")] * 50))


def _history(turns: int) -> list[Any]:
    out: list[Any] = []
    for i in range(turns):  # ~4k estimated tokens each side
        out += [HumanMessage(f"question {i} " + "x" * 16000), AIMessage(f"answer {i} " + "y" * 16000)]
    return out


@pytest.fixture
def agent(tmp_hermes_home: Path):
    CALLS.clear()
    ws = tmp_hermes_home / "ws"
    ws.mkdir()
    g = create_hermes_agent(
        HermesConfig.resolve(use_toml=False), workspace=ws, session_id="c267", model=_fake("main"), aux_model=_fake("aux")
    )
    yield g
    _close_agent_resources(g)


def _ask(g: Any, messages: list[Any]) -> dict:
    return g.invoke({"messages": messages}, {"configurable": {"thread_id": "c267"}})


def _main_calls() -> list[list[Any]]:
    return [m for name, m in CALLS if name == "main"]


def _aux_calls() -> int:
    return sum(1 for name, _ in CALLS if name == "aux")


def test_compression_replaces_the_middle_and_keeps_the_question_last(agent):
    out = _ask(agent, [*_history(15), HumanMessage("What did I ask first?")])

    assert _aux_calls() == 1
    sent = _main_calls()[-1]
    # The user's question is still the last thing the model sees.
    assert isinstance(sent[-1], HumanMessage) and sent[-1].content == "What did I ask first?"
    # Only the system prompt is a system message; the summary is not one.
    assert [i for i, m in enumerate(sent) if isinstance(m, SystemMessage)] == [0]
    summaries = [m for m in sent if str(m.content).startswith(SUMMARY_PREFIX)]
    assert len(summaries) == 1
    # Nothing summarised is still there: the history shrank.
    assert len(out["messages"]) < 31
    assert len(sent) - 1 == len(out["messages"]) - 1  # the model saw the state, minus its own reply


def test_next_turn_does_not_compress_again(agent):
    _ask(agent, [*_history(15), HumanMessage("What did I ask first?")])
    out = _ask(agent, [HumanMessage("And second?")])

    assert _aux_calls() == 1  # the summary from the first turn is enough
    assert sum(str(m.content).startswith(SUMMARY_PREFIX) for m in out["messages"]) == 1
    assert _main_calls()[-1][-1].content == "And second?"


def test_anthropic_accepts_the_compressed_request(agent):
    """The issue's fatal case: Anthropic rejects a system message after the first."""
    fmt = pytest.importorskip("langchain_anthropic.chat_models")._format_messages

    _ask(agent, [*_history(15), HumanMessage("What did I ask first?")])
    fmt(_main_calls()[-1], model="claude-sonnet-4-6")  # raised "Received multiple non-consecutive system messages." before


def test_tail_never_starts_with_an_orphaned_tool_result():
    """A cut between a tool call and its result would leave a result with no call."""
    mw = HermesCompressionMiddleware(model=None, aux_model=None, protect_first_n=1, protect_last_n=2)
    mw.threshold_tokens = 0
    mw.tail_token_budget = 0
    mw._summarise = lambda middle: "summary"  # type: ignore[method-assign]
    msgs: list[Any] = [HumanMessage("start")]
    for i in range(6):
        msgs.append(AIMessage("", tool_calls=[{"name": "ls", "id": f"t{i}", "args": {}}]))
        msgs.append(ToolMessage("x" * 50, tool_call_id=f"t{i}", name="ls"))
    msgs.append(ToolMessage("y", tool_call_id="t5b", name="ls"))  # two results for the last call's batch
    msgs[-3] = AIMessage("", tool_calls=[{"name": "ls", "id": "t5", "args": {}}, {"name": "ls", "id": "t5b", "args": {}}])

    out = mw.compress(msgs)
    summary_at = next(i for i, m in enumerate(out) if str(m.content).startswith("[CONTEXT COMPACTION"))
    tail = out[summary_at + 1 :]
    assert not isinstance(tail[0], ToolMessage)
    called = {tc["id"] for m in out if isinstance(m, AIMessage) for tc in m.tool_calls}
    assert all(m.tool_call_id in called for m in out if isinstance(m, ToolMessage))


def test_head_keeps_a_tool_calls_results_with_it():
    mw = HermesCompressionMiddleware(model=None, aux_model=None, protect_first_n=2, protect_last_n=1)
    mw.threshold_tokens = 0
    mw.tail_token_budget = 0
    mw._summarise = lambda middle: "summary"  # type: ignore[method-assign]
    msgs: list[Any] = [
        HumanMessage("start"),
        AIMessage("", tool_calls=[{"name": "ls", "id": "a", "args": {}}]),
        ToolMessage("r", tool_call_id="a", name="ls"),
        AIMessage("middle " * 50),
        HumanMessage("more " * 50),
        AIMessage("middle " * 50),
        HumanMessage("last"),
    ]
    out = mw.compress(msgs)
    called = {tc["id"] for m in out if isinstance(m, AIMessage) for tc in m.tool_calls}
    answered = {m.tool_call_id for m in out if isinstance(m, ToolMessage)}
    assert called == answered
