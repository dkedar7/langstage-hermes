"""Compression in a long tool loop keeps the request being worked on (gh #278).

The request could fall in the summarised middle. The summary then told the model to
answer only the user message after it, and there was none, so it dropped the task.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langstage_hermes import compression
from langstage_hermes.compression import SUMMARY_PREFIX, HermesCompressionMiddleware

TASK = "Read every module and tell me which ones define x7_1. Do not edit anything."


def _loop(start: int, steps: int) -> list[Any]:
    out: list[Any] = []
    for i in range(start, start + steps):
        call = {"name": "read_file", "args": {"file_path": f"/mod{i}.py"}, "id": f"c{i}"}
        out += [AIMessage("", tool_calls=[call]), ToolMessage(f"mod{i} " + "x" * 4000, tool_call_id=f"c{i}")]
    return out


def _chat(*texts: str) -> list[Any]:
    out: list[Any] = []
    for text in texts:
        out += [HumanMessage(text), AIMessage("ok")]
    return out


def _middleware(fail: bool = False) -> HermesCompressionMiddleware:
    replies = iter([]) if fail else iter([AIMessage("(summary)")] * 9)
    return HermesCompressionMiddleware(model=None, aux_model=GenericFakeChatModel(messages=replies), context_length=20_000)


def _users(messages: list[Any]) -> list[str]:
    return [m.content for m in messages if isinstance(m, HumanMessage)]


@pytest.mark.parametrize("fail", [False, True])
def test_a_request_in_the_middle_follows_the_summary(fail: bool) -> None:
    before = [*_chat("hello", "I have a python project"), HumanMessage(TASK), *_loop(0, 22)]
    after = _middleware(fail).compress(before)
    assert len(after) < len(before)
    *_, summary, request = _users(after)
    assert summary.startswith(SUMMARY_PREFIX) and request == TASK
    at = [m.content for m in after].index(TASK)
    assert after[at - 1].content == summary
    assert isinstance(after[at + 1], AIMessage) and after[at + 1].tool_calls  # no orphaned result


def test_it_survives_the_next_compressions_once() -> None:
    mw = _middleware()
    messages = [*_chat("hello", "I have a python project"), HumanMessage(TASK), *_loop(0, 22)]
    for n in range(1, 4):
        messages = [*mw.compress(messages), *_loop(22 * n, 22)]
    after = mw.compress(messages)
    assert _users(after)[-1] == TASK and _users(after).count(TASK) == 1


def test_a_request_in_the_head_is_pointed_to() -> None:
    after = _middleware().compress([HumanMessage(TASK), *_loop(0, 22)])
    assert _users(after)[0] == TASK and len(_users(after)) == 2
    assert _users(after)[1].startswith(compression.SUMMARY_PREFIX_REQUEST_ABOVE)


def test_a_request_in_the_tail_is_left_where_it_is() -> None:
    before = [*_chat("hello", "I have a python project"), *_loop(0, 22), AIMessage("done"), HumanMessage(TASK)]
    after = _middleware().compress(before)
    assert after[-1].content == TASK and _users(after).count(TASK) == 1
    assert _users(after)[-2].startswith(SUMMARY_PREFIX)
