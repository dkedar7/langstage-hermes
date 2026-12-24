"""`/compress` forces context compression on demand (gh #59, #268).

The README Quick start lists `/compress` ("force context compression"). It builds a
HermesCompressionMiddleware from the resolved config (mirroring how the agent wires
it) and compresses the conversation in the agent's checkpointer, falling back to a
non-model summary when the summariser can't run (so it works keyless).

gh #268: it used to read ``state["messages"]``, a REPL-side list nothing filled, so
it always answered "nothing to compress". These tests seed the real agent thread.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from langstage_hermes import create_hermes_agent
from langstage_hermes.cli import _slash_compress
from langstage_hermes.compression import SUMMARY_PREFIX
from langstage_hermes.config import HermesConfig
from langstage_hermes.demo import _close_agent_resources

SENT: list[list[Any]] = []


class _Fake(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kw: Any) -> Any:
        return self

    def _generate(self, messages: list[Any], *a: Any, **k: Any) -> Any:
        SENT.append(list(messages))
        return super()._generate(messages, *a, **k)


def _no_keys(monkeypatch):
    # Force the keyless fallback-summary path: deterministic, no network/model call.
    for var in list(os.environ):
        if "API_KEY" in var or var.startswith(("LANGSTAGE_HERMES", "DEEPAGENT_HERMES")):
            monkeypatch.delenv(var, raising=False)


@pytest.fixture
def chat(tmp_hermes_home: Path, monkeypatch):
    """The REPL state dict `chat` keeps: the agent, its session id and the config."""
    _no_keys(monkeypatch)
    SENT.clear()
    ws = tmp_hermes_home / "ws"
    ws.mkdir()
    cfg = HermesConfig.resolve(use_toml=False)
    agent = create_hermes_agent(cfg, workspace=ws, session_id="s268", model=_Fake(messages=iter([AIMessage("reply")] * 20)))
    st = {"agent": agent, "session_id": "s268", "cfg": cfg, "messages": []}
    yield st
    _close_agent_resources(agent)


def _thread(st: dict) -> dict:
    return {"configurable": {"thread_id": st["session_id"]}}


def _seed(st: dict, messages: list[Any]) -> None:
    st["agent"].update_state(_thread(st), {"messages": messages})


def _messages(st: dict) -> list[Any]:
    return st["agent"].get_state(_thread(st)).values.get("messages") or []


def _long_history() -> list[Any]:
    # 3 small head + 10 large middle + 20 small tail (protect_first_n=3, protect_last_n=20),
    # so there is a real middle to summarise and tokens genuinely drop.
    messages: list[Any] = [HumanMessage(content="hi"), AIMessage(content="hello"), HumanMessage(content="ok")]
    for i in range(10):
        messages.append(AIMessage(content=f"middle {i} " + ("lorem ipsum dolor sit amet " * 60)))
    for i in range(20):
        messages.append(HumanMessage(content=f"tail {i}") if i % 2 == 0 else AIMessage(content=f"tail {i}"))
    return messages


def test_compress_reduces_the_live_conversation(chat, capsys):
    _seed(chat, _long_history())
    n_before = len(_messages(chat))

    _slash_compress("", chat)

    after = _messages(chat)
    assert "Compressed context" in capsys.readouterr().out
    assert len(after) < n_before  # replaced, not appended to
    assert sum(str(m.content).startswith(SUMMARY_PREFIX) for m in after) == 1
    assert not any(str(m.content).startswith("middle ") for m in after)


def test_next_turn_sends_the_compressed_history(chat):
    _seed(chat, _long_history())
    _slash_compress("", chat)
    kept = len(_messages(chat))

    chat["agent"].invoke({"messages": [HumanMessage("after compress")]}, _thread(chat))

    sent = SENT[-1]
    assert sent[-1].content == "after compress"
    assert len(sent) == 1 + kept + 1  # system prompt + compressed history + the new message
    assert any(str(m.content).startswith(SUMMARY_PREFIX) for m in sent)


def test_compress_after_real_turns(chat, capsys):
    """The issue's repro: talk first, then /compress (it said "no messages yet")."""
    chat["cfg"].compression_protect_first_n = 1
    chat["cfg"].compression_protect_last_n = 2
    for i in range(6):
        chat["agent"].invoke({"messages": [HumanMessage(f"turn {i} " + "words " * 100)]}, _thread(chat))
    n_before = len(_messages(chat))

    _slash_compress("", chat)

    assert "nothing to compress" not in capsys.readouterr().out
    assert len(_messages(chat)) < n_before


def test_compress_on_empty_history_is_a_no_op(chat, capsys):
    _slash_compress("", chat)
    assert _messages(chat) == []
    assert "nothing to compress" in capsys.readouterr().out.lower()


def test_compress_on_tiny_history_reports_already_minimal(chat, capsys):
    _seed(chat, [HumanMessage(content="hi"), AIMessage(content="hello")])
    _slash_compress("", chat)
    # too little to gain from compressing — history left untouched, said so.
    assert len(_messages(chat)) == 2
    assert "minimal" in capsys.readouterr().out.lower()


def test_compress_without_an_agent_says_nothing_to_compress(capsys):
    _slash_compress("", {"cfg": HermesConfig.resolve(use_toml=False), "messages": []})
    assert "nothing to compress" in capsys.readouterr().out.lower()
