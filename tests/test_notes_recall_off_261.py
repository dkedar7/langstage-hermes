"""gh #261: `memory notes` and `tools` say whether the agent really gets `memory_recall`.

`memory.provider` is unset by default, so the agent has no `memory_recall` tool and
never reads `<HERMES_HOME>/memories/notes`. `memory notes` still previewed recall and
promised "the agent surfaces relevant sections on demand", and `tools` listed the same
`memory  1 tool(s)` whether the provider was on or off. Both now follow what
`create_hermes_agent` binds, which these tests check against a real build.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import ClassVar

import pytest
from click.testing import CliRunner
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from langstage_hermes.agent import create_hermes_agent
from langstage_hermes.cli import _slash_tools, cli
from langstage_hermes.config import HermesConfig
from langstage_hermes.tools.toolsets import recall_off_reason

ENV = (
    "LANGSTAGE_HERMES_MEMORY_PROVIDER",
    "LANGSTAGE_HERMES_AGENT_DISABLED_TOOLSETS",
    "LANGSTAGE_HERMES_MEMORY_ENABLED",
    "LANGSTAGE_HERMES_MEMORY_USER_PROFILE_ENABLED",
)

# (env overrides, does the agent get memory_recall?)
CASES = [
    ({}, False),
    ({"LANGSTAGE_HERMES_MEMORY_PROVIDER": "markdown"}, True),
    ({"LANGSTAGE_HERMES_MEMORY_PROVIDER": "nope"}, False),
    ({"LANGSTAGE_HERMES_MEMORY_PROVIDER": "markdown", "LANGSTAGE_HERMES_AGENT_DISABLED_TOOLSETS": "memory"}, False),
    (
        {
            "LANGSTAGE_HERMES_MEMORY_PROVIDER": "markdown",
            "LANGSTAGE_HERMES_MEMORY_ENABLED": "false",
            "LANGSTAGE_HERMES_MEMORY_USER_PROFILE_ENABLED": "false",
        },
        False,
    ),
]
IDS = ["default", "markdown", "unknown", "memory-disabled", "layers-off"]


class _Seen(BaseChatModel):
    tools: ClassVar[list[str]] = []

    @property
    def _llm_type(self) -> str:
        return "seen"

    def bind_tools(self, tools, **kw):
        type(self).tools = sorted(getattr(t, "name", None) or t.get("name") for t in tools)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])


@pytest.fixture
def home(tmp_hermes_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for var in ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_hermes_home


def _note(home: Path) -> None:
    d = home / "memories" / "notes"
    d.mkdir(parents=True, exist_ok=True)
    (d / "ops.md").write_text("# Ops\n## Rollback\nUse kubectl rollout undo deploy/web.\n", encoding="utf-8")


def _bound(tmp_path: Path) -> list[str]:
    m = _Seen()
    g = create_hermes_agent(HermesConfig.resolve(), workspace=str(tmp_path), model=m, aux_model=m)
    g.invoke({"messages": [{"role": "user", "content": "hi"}]})
    return _Seen.tools


def _run(*args: str) -> str:
    r = CliRunner().invoke(cli, list(args))
    assert r.exit_code == 0, r.output
    return r.output


# ── memory notes ─────────────────────────────────────────────────────


def test_the_default_preview_says_the_agent_wont_recall(home: Path) -> None:
    _note(home)
    out = _run("memory", "notes", "rollback")
    assert "kubectl rollout undo" in out  # still previews
    assert "the agent won't recall these notes" in out
    assert 'provider = "markdown"' in out


def test_with_the_markdown_provider_the_preview_has_no_warning(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _note(home)
    monkeypatch.setenv("LANGSTAGE_HERMES_MEMORY_PROVIDER", "markdown")
    out = _run("memory", "notes", "rollback")
    assert "kubectl rollout undo" in out
    assert "won't recall" not in out


def test_a_miss_also_says_recall_is_off(home: Path) -> None:
    _note(home)
    out = _run("memory", "notes", "zzzqqq")
    assert 'No notes match "zzzqqq"' in out
    assert "won't recall" in out


def test_the_empty_state_hint_doesnt_promise_recall_when_off(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = _run("memory", "notes", "rollback")
    assert "No notes yet" in out
    assert "surfaces relevant sections on demand" not in out
    assert "recall is off" in out
    monkeypatch.setenv("LANGSTAGE_HERMES_MEMORY_PROVIDER", "markdown")
    out = _run("memory", "notes", "rollback")
    assert "surfaces relevant sections on demand" in out
    assert "recall is off" not in out


@pytest.mark.parametrize(("env", "binds"), CASES, ids=IDS)
def test_json_enabled_matches_what_the_agent_binds(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env: dict, binds: bool
) -> None:
    _note(home)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    data = json.loads(_run("memory", "notes", "rollback", "--json"))
    assert data["count"] == 1
    assert ("memory_recall" in _bound(tmp_path)) is binds
    assert data["enabled"] is binds
    assert (data["off_reason"] is None) is binds


def test_another_provider_doesnt_read_these_notes() -> None:
    """`memory notes` previews the markdown provider only; any other one is "off" for it."""
    from langstage_hermes.memory.provider import _REGISTRY, MemoryProvider, register_provider

    class _Other(MemoryProvider):
        name = "other-261"

        def recall(self, query: str, *, limit: int = 5) -> list[str]:
            return []

    register_provider("other-261", _Other)
    try:
        cfg = HermesConfig.resolve(overrides={"memory_provider": "other-261"})
        assert recall_off_reason(cfg) is None
        assert "doesn't read these notes" in (recall_off_reason(cfg, provider="markdown") or "")
    finally:
        _REGISTRY.pop("other-261", None)


# ── tools / /tools ───────────────────────────────────────────────────


def _memory_block(out: str) -> str:
    m = re.search(r"[●✗] memory\b.*?(?=\n  [●○✗] )", out, re.S)
    assert m, out
    return m.group(0)


@pytest.mark.parametrize(("env", "binds"), CASES, ids=IDS)
def test_tools_lists_memory_recall_only_when_bound(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env: dict, binds: bool
) -> None:
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    block = _memory_block(_run("tools"))
    assert ("memory_recall" in _bound(tmp_path)) is binds
    assert ("· memory_recall" in block) is binds
    if binds:
        assert "2 tool(s)" in block
    # Never the old static "(also memory_recall when ...)" note, which read the same on or off.
    assert "also memory_recall when" not in block


def test_tools_says_why_recall_is_off_by_default(home: Path) -> None:
    block = _memory_block(_run("tools"))
    assert "1 tool(s)" in block
    assert "memory_recall off: memory.provider is not set" in block


@pytest.mark.parametrize(("env", "binds"), CASES, ids=IDS)
def test_slash_tools_matches(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], env: dict, binds: bool
) -> None:
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    _slash_tools("", {"cfg": HermesConfig.resolve()})
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if re.match(r"\s+[●✗] memory\b", ln))
    assert ("memory_recall" in line) is binds
