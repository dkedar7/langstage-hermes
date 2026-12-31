"""Small confirmed findings from the rolling list (gh #271)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

from langstage_hermes import agui_stream, cli
from langstage_hermes.extractors import SkillViewExtractor
from langstage_hermes.plugins.builtin.markdown_provider import MarkdownProvider
from langstage_hermes.prompts import PromptAssemblyMiddleware
from langstage_hermes.skills.library import SkillLibrary
from langstage_hermes.skills.tools import _skill_manage_mutate
from langstage_hermes.tools.toolsets import resolve_enabled

NOT_FOUND = '{"success": false, "error": "skill \'trip-packing\' not found"}'


def _create(library: SkillLibrary, **args: Any) -> dict[str, Any]:
    empty = dict(description="", body="b", category="", old_str="", new_str="", frontmatter_data=None, tool_call_id="1")
    out = _skill_manage_mutate(library, action="create", name="my-skill", **{**empty, **args})
    return json.loads(out.update["messages"][0].content)


def test_a_refused_skill_call_logs_no_traceback(tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch):
    library = SkillLibrary([tmp_path])
    assert _create(library)["error"] == "create: 'description' is required"
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def broken(*a: Any, **k: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(library, "write", broken)  # a real failure still does
    assert _create(library, description="d")["error"] == "disk full"
    assert [r for r in caplog.records if r.exc_info]


def test_a_failed_skill_view_is_not_a_loaded_skill():
    assert SkillViewExtractor().extract(NOT_FOUND) is None
    assert SkillViewExtractor().extract('{"success": true}')["loaded"] is True


def test_chat_shows_why_a_tool_call_was_refused(monkeypatch, capsys):
    frames = [
        {"type": "tool_start", "name": "memory"},
        {"type": "tool_end", "name": "memory", "result": '{"success": false, "error": "Memory at 2,190/2,200 chars."}'},
        {"type": "tool_start", "name": "ls"},
        {"type": "tool_end", "name": "ls", "result": "['/a.txt']"},
    ]
    monkeypatch.setattr(agui_stream, "stream_frames_sync", lambda *a, **k: iter(frames))
    state = {"session_id": "s", "_agui_agent": object(), "cfg": SimpleNamespace(agent_max_iterations=5)}
    cli._run_agent_turn_agui(object(), "hi", state)
    out = capsys.readouterr().out
    assert "✗ memory: Memory at 2,190/2,200 chars." in out
    assert "✗ ls" not in out


def test_the_prompt_names_only_tools_that_exist(tmp_path: Path):
    enabled = list(resolve_enabled(disabled_toolsets=set(), platform="cli"))
    assert "computer_use" in enabled
    prompt = PromptAssemblyMiddleware(enabled_toolsets=enabled, workspace_root=tmp_path).assemble(model_id="gpt-5")
    assert "computer_use" not in prompt
    # Once per block that sends the model to a terminal or web search it may not have.
    assert prompt.count("never call a tool that isn't in your list") == 2


@pytest.mark.parametrize("top_level", [False, True])
def test_notes_in_subfolders_are_mentioned_on_a_miss(tmp_hermes_home: Path, top_level: bool):
    notes = tmp_hermes_home / "memories" / "notes"
    (notes / "etcd").mkdir(parents=True)
    (notes / "etcd" / "q.md").write_text("# Quorum\nrestore it\n", encoding="utf-8")
    if top_level:
        (notes / "a.md").write_text("# Parking\nLot B\n", encoding="utf-8")
    out = CliRunner().invoke(cli.cli, ["memory", "notes", "quorum"]).output
    assert "1 note in subfolders not searched" in out and "No notes yet" not in out
    assert "1 note in subfolders not searched" in MarkdownProvider().recall("quorum")[0]
    if top_level:
        assert len(MarkdownProvider().recall("parking")) == 1
