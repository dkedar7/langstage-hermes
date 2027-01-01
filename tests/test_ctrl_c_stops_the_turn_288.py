"""Ctrl-C ends the turn: nothing of it runs later, unseen (gh #288)."""

import asyncio
import types

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph

from langstage_hermes import cli
from langstage_hermes.agui_stream import _session_loop, build_session_agent, stream_frames_sync


@pytest.fixture
def chat():
    """An agent that thinks for a while, then deletes; and what it did."""
    did: list[str] = []

    async def think(state):
        if state["messages"][-1].content == "delete":
            await asyncio.sleep(0.3)
        return {}

    def act(state):
        text = state["messages"][-1].content
        did.append(text)
        return {"messages": [AIMessage(f"did {text}")]}

    g = StateGraph(MessagesState)
    g.add_node("think", think)
    g.add_node("act", act)
    g.add_edge(START, "think")
    g.add_edge("think", "act")
    return g.compile(checkpointer=InMemorySaver()), did


def _ctrl_c_soon():
    def press():
        raise KeyboardInterrupt

    _session_loop().call_later(0.1, press)


def test_the_stopped_turn_does_not_run_during_the_next_one(chat):
    graph, did = chat
    agent = build_session_agent(graph)
    _ctrl_c_soon()
    with pytest.raises(KeyboardInterrupt):
        list(stream_frames_sync(agent, "delete", "t", state={}))
    assert not asyncio.all_tasks(_session_loop())
    _session_loop().run_until_complete(asyncio.sleep(0.5))
    frames = list(stream_frames_sync(agent, "hello", "t", state={}))
    assert did == ["hello"] and frames[-1]["type"] == "complete"


def test_the_chat_says_stopped_and_goes_on(chat, capsys):
    graph, did = chat
    state = {"session_id": "t", "cfg": types.SimpleNamespace(agent_max_iterations=5)}
    _ctrl_c_soon()
    cli._run_agent_turn(graph, "delete", state)
    out = capsys.readouterr().out
    assert "stopped" in out and "failed" not in out
    cli._run_agent_turn(graph, "hello", state)
    assert "did hello" in capsys.readouterr().out and did == ["hello"]
