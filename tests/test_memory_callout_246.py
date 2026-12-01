"""gh #246: chat never showed "◆ user memory added" when the agent saved a memory.

``MemoryExtractor`` needs ``action`` and ``target`` in the tool result, but the
``memory`` tool's result had no ``action``, so the extractor never fired on a real
call. The old smoke test fed it a hand-written payload that did. These tests run
the real tool's output through the extractor and the chat's renderer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from langstage_hermes.cli import _render_extraction_frame
from langstage_hermes.extractors import MemoryExtractor
from langstage_hermes.memory.tool import _make_memory_tool


@pytest.fixture
def home(tmp_hermes_home: Path) -> Path:
    return tmp_hermes_home


_CALLS = iter(range(1, 1_000_000))


def _content(tool: Any, **args: Any) -> str:
    cmd = tool.invoke({"args": args, "name": "memory", "type": "tool_call", "id": f"c{next(_CALLS)}"})
    return cmd.update["messages"][0].content


@pytest.fixture
def tool(home: Path) -> Any:
    return _make_memory_tool(memory_char_limit=2200, user_char_limit=1375)


def test_every_result_names_its_action(tool: Any) -> None:
    added = json.loads(_content(tool, action="add", target="user", entry="Prefers tables."))
    assert added["success"] is True and added["action"] == "add"
    replaced = json.loads(_content(tool, action="replace", target="user", index=0, entry="Prefers short tables."))
    assert replaced["action"] == "replace"
    read = json.loads(_content(tool, action="read", target="user"))
    assert read["action"] == "read"
    removed = json.loads(_content(tool, action="remove", target="user", index=0))
    assert removed["action"] == "remove"
    failed = json.loads(_content(tool, action="remove", target="user", index=5))
    assert failed["success"] is False and failed["action"] == "remove"


@pytest.mark.parametrize(
    ("args", "subtype"),
    [
        ({"action": "add", "target": "user", "entry": "Prefers tables."}, "memory_added"),
        ({"action": "add", "target": "memory", "entry": "The repo uses uv."}, "memory_added"),
    ],
)
def test_the_extractor_fires_on_the_real_result(tool: Any, args: dict, subtype: str) -> None:
    out = MemoryExtractor().extract(_content(tool, **args))
    assert out == {"action": "add", "target": args["target"], "extracted_subtype": subtype}


def test_replace_and_remove_fire_too(tool: Any) -> None:
    _content(tool, action="add", target="user", entry="Prefers tables.")
    ex = MemoryExtractor()
    assert (
        ex.extract(_content(tool, action="replace", target="user", index=0, entry="Prefers short tables."))["extracted_subtype"]
        == "memory_replaced"
    )
    assert ex.extract(_content(tool, action="remove", target="user", index=0))["extracted_subtype"] == "memory_removed"


def test_a_refused_call_gets_no_callout(tool: Any) -> None:
    ex = MemoryExtractor()
    assert ex.extract(_content(tool, action="remove", target="user", index=3)) is None
    assert ex.extract(_content(tool, action="add", target="user", entry="")) is None


def _render(tool: Any, capsys: pytest.CaptureFixture[str], **args: Any) -> str:
    data = MemoryExtractor().extract(_content(tool, **args))
    if data is not None:
        _render_extraction_frame({"extracted_type": "memory_updated", "data": data})
    return capsys.readouterr().out


def test_chat_prints_the_callout(tool: Any, capsys: pytest.CaptureFixture[str]) -> None:
    out = _render(tool, capsys, action="add", target="user", entry="Prefers tables.")
    assert "◆ user memory added" in out


def test_chat_skips_a_read(tool: Any, capsys: pytest.CaptureFixture[str]) -> None:
    assert _render(tool, capsys, action="read", target="user") == ""
