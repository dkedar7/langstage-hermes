"""gh #248: chat ``/toolsets`` showed ``✓ cronjob`` with ``[cron] agent_tool = false``.

``/toolsets`` asked ``config_off_reason`` only about ``memory`` (gh #228), so any other
config gate, ``cronjob``'s by default, read as enabled while the agent had no such
tool. It now asks for every toolset, as ``langstage-hermes tools`` does (gh #220).
The ✓ list is checked here against the tools the agent actually binds.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from langstage_hermes import create_hermes_agent
from langstage_hermes.cli import _slash_toolsets
from langstage_hermes.config import HermesConfig
from langstage_hermes.tools.toolsets import IMPLEMENTED_TOOLSETS, toolset_of


class _Fake(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kw: Any) -> Any:
        return self


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LANGSTAGE_HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    for var in (
        "LANGSTAGE_HERMES_AGENT_DISABLED_TOOLSETS",
        "LANGSTAGE_HERMES_CRON_AGENT_TOOL",
        "LANGSTAGE_HERMES_MEMORY_MEMORY_ENABLED",
        "LANGSTAGE_HERMES_MEMORY_USER_PROFILE_ENABLED",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _shown(cfg: HermesConfig, capsys: pytest.CaptureFixture[str], agent: Any = None) -> tuple[set[str], str]:
    capsys.readouterr()
    _slash_toolsets("", {"cfg": cfg, "agent": agent})
    out = capsys.readouterr().out
    return set(re.findall(r"✓ (\w+)", out)), out


def _agent(cfg: HermesConfig, ws: Path) -> Any:
    return create_hermes_agent(
        cfg,
        model=_Fake(messages=iter([AIMessage("ok")])),
        aux_model=_Fake(messages=iter([AIMessage("x")] * 5)),
        workspace=ws,
    )


def _bound_toolsets(graph: Any) -> set[str]:
    tools = set(graph.nodes["tools"].bound.tools_by_name)
    if not graph.langstage_hermes_has_shell:
        # deepagents drops `execute` from what the model sees without a sandbox backend (gh #251).
        tools.discard("execute")
    return {toolset_of(name) for name in tools} & set(IMPLEMENTED_TOOLSETS)


@pytest.mark.parametrize(
    "overrides",
    [
        {},  # the default: [cron] agent_tool = false
        {"cron_agent_tool": True},
        {"agent_disabled_toolsets": ["file"]},
        {"memory_enabled": False, "memory_user_profile_enabled": False},
    ],
    ids=["default", "cron-tool-on", "file-disabled", "memory-off"],
)
def test_the_tick_marks_match_the_bound_tools(home: Path, capsys: pytest.CaptureFixture[str], overrides: dict) -> None:
    cfg = HermesConfig.resolve(overrides=overrides)
    graph = _agent(cfg, home)
    shown, _ = _shown(cfg, capsys, graph)
    assert shown == _bound_toolsets(graph)


def test_the_issue_repro_says_why_cronjob_is_off(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    shown, out = _shown(HermesConfig.resolve(), capsys)
    assert "cronjob" not in shown
    assert "✗ cronjob  (off: [cron] agent_tool = false)" in out


def test_turning_the_cron_tool_on_shows_it(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    shown, _ = _shown(HermesConfig.resolve(overrides={"cron_agent_tool": True}), capsys)
    assert "cronjob" in shown
