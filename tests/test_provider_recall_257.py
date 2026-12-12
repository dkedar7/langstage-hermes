"""`memory.provider` reaches the agent as the `memory_recall` tool (gh #257)."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest
from click.testing import CliRunner
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from langstage_hermes import HermesConfig, hermes_middleware
from langstage_hermes.agent import create_hermes_agent
from langstage_hermes.plugins.builtin.markdown_provider import search_notes

NOTE = "# Ops\n\n## Rollback procedure\nTo roll back a deploy run `kubectl rollout undo deploy/zebracorn`.\n"


class _Rec(BaseChatModel):
    """Calls memory_recall once (if bound), then answers; records what it saw."""

    seen_tools: ClassVar[list] = []
    seen_text: ClassVar[list] = []

    @property
    def _llm_type(self) -> str:
        return "rec"

    def bind_tools(self, tools, **kw):
        type(self).seen_tools = sorted(getattr(t, "name", None) or t.get("name") for t in tools)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        type(self).seen_text.append("\n".join(str(m.content) for m in messages))
        called = any(getattr(m, "type", "") == "tool" for m in messages)
        if "memory_recall" in type(self).seen_tools and not called:
            msg = AIMessage(
                content="",
                tool_calls=[{"name": "memory_recall", "args": {"query": "rollback deploy"}, "id": "r1"}],
            )
        else:
            msg = AIMessage(content="ok")
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.fixture
def notes(tmp_hermes_home: Path) -> Path:
    d = tmp_hermes_home / "memories" / "notes"
    d.mkdir(parents=True)
    (d / "ops.md").write_text(NOTE, encoding="utf-8")
    _Rec.seen_tools, _Rec.seen_text = [], []
    return d


def _run(cfg: HermesConfig, tmp_path: Path) -> None:
    m = _Rec()
    g = create_hermes_agent(cfg, workspace=str(tmp_path), model=m, aux_model=m)
    g.invoke({"messages": [{"role": "user", "content": "How do I roll back a deploy?"}]})


def test_the_note_reaches_the_model(notes, tmp_path):
    _run(HermesConfig.resolve(overrides={"memory_provider": "markdown"}), tmp_path)
    assert "memory_recall" in _Rec.seen_tools
    assert "zebracorn" in _Rec.seen_text[-1]


def test_no_provider_no_tool(notes, tmp_path):
    _run(HermesConfig.resolve(overrides={"memory_provider": ""}), tmp_path)
    assert "memory_recall" not in _Rec.seen_tools


def test_an_unknown_provider_adds_no_tool(notes, tmp_path):
    _run(HermesConfig.resolve(overrides={"memory_provider": "nope"}), tmp_path)
    assert "memory_recall" not in _Rec.seen_tools


def test_disabling_the_memory_toolset_hides_it(notes, tmp_path):
    cfg = HermesConfig.resolve(overrides={"memory_provider": "markdown", "agent_disabled_toolsets": ["memory"]})
    _run(cfg, tmp_path)
    assert "memory_recall" not in _Rec.seen_tools


def test_hermes_middleware_adds_it(notes):
    cfg = HermesConfig.resolve(overrides={"memory_provider": "markdown"})
    mw = hermes_middleware(config=cfg, aux_model=_Rec())
    names = {getattr(t, "name", "") for m in mw for t in (getattr(m, "tools", None) or [])}
    assert "memory_recall" in names
    (tool,) = [t for m in mw for t in (getattr(m, "tools", None) or []) if t.name == "memory_recall"]
    assert "zebracorn" in tool.invoke({"query": "rollback"})
    assert "No notes match" in tool.invoke({"query": "unrelated words entirely"})


def test_a_non_utf8_note_is_skipped_not_fatal(notes):
    (notes / "bin.md").write_bytes(b"\xff\xfe bad bytes rollback\n")
    hits = search_notes("rollback", notes)
    assert hits and "zebracorn" in hits[0]


def test_memory_notes_cli_survives_a_non_utf8_note(notes):
    from langstage_hermes.cli import cli

    (notes / "bin.md").write_bytes(b"\xff\xfe bad bytes rollback\n")
    r = CliRunner().invoke(cli, ["memory", "notes", "rollback"])
    assert r.exit_code == 0, r.output
    assert "zebracorn" in r.output
