"""gh #251: chat ``/toolsets`` showed ``✓ terminal`` and the prompt promised a shell.

The agent ``chat`` builds uses the default workspace backend, which has no shell, so
deepagents never gives the model ``execute``. ``/toolsets`` now says terminal is off
for that reason, and the default identity no longer claims "terminal commands, code
execution". A sandbox backend still shows ``✓ terminal``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from deepagents.backends.filesystem import FilesystemBackend
from deepagents.backends.protocol import ExecuteResponse, SandboxBackendProtocol
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from langstage_hermes import create_hermes_agent
from langstage_hermes.cli import _slash_toolsets
from langstage_hermes.config import HermesConfig
from langstage_hermes.prompts import load_prompt
from langstage_hermes.tools.toolsets import backend_has_shell

SEEN: list[list[str]] = []
PROMPTS: list[str] = []


class _Fake(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kw: Any) -> Any:
        SEEN.append(sorted(getattr(t, "name", None) or t.get("name", "") for t in tools))
        return self

    def _generate(self, messages, *a, **k):  # type: ignore[override]
        PROMPTS.append(str(messages[0].content))
        return super()._generate(messages, *a, **k)


class _Sandbox(FilesystemBackend, SandboxBackendProtocol):
    @property
    def id(self) -> str:
        return "test-sandbox"

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        return ExecuteResponse(output="", exit_code=0, truncated=False)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LANGSTAGE_HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("LANGSTAGE_HERMES_AGENT_DISABLED_TOOLSETS", raising=False)
    monkeypatch.chdir(tmp_path)
    SEEN.clear()
    PROMPTS.clear()
    return tmp_path


def _build(ws: Path, backend: Any = None) -> Any:
    return create_hermes_agent(
        HermesConfig.resolve(),
        model=_Fake(messages=iter([AIMessage("ok")])),
        aux_model=_Fake(messages=iter([AIMessage("x")] * 5)),
        workspace=ws,
        backend=backend,
    )


def _toolsets_output(agent: Any, capsys: pytest.CaptureFixture[str]) -> str:
    capsys.readouterr()
    _slash_toolsets("", {"cfg": HermesConfig.resolve(), "agent": agent})
    return capsys.readouterr().out


def test_the_default_backend_shows_terminal_off_and_the_model_has_no_execute(home: Path, capsys) -> None:
    agent = _build(home)
    out = _toolsets_output(agent, capsys)
    assert "✓ terminal" not in out
    assert "✗ terminal  (off: no sandbox backend; the default workspace backend has no shell)" in out
    agent.invoke({"messages": [{"role": "user", "content": "hi"}]}, {"configurable": {"thread_id": "t"}})
    assert "execute" not in SEEN[-1]
    assert "terminal commands" not in PROMPTS[-1] and "code execution" not in PROMPTS[-1]


def test_a_sandbox_backend_shows_terminal_on(home: Path, capsys) -> None:
    sandbox = _Sandbox(root_dir=str(home), virtual_mode=True)
    assert backend_has_shell(sandbox)
    agent = _build(home, backend=sandbox)
    assert "✓ terminal" in _toolsets_output(agent, capsys)


def test_an_agent_spec_is_not_second_guessed(home: Path, capsys) -> None:
    # A --agent spec builds its own tools; /toolsets only knows the config there.
    assert "✓ terminal" in _toolsets_output(object(), capsys)


def test_the_identity_no_longer_promises_a_shell() -> None:
    text = load_prompt("default_identity.md")
    assert "terminal commands" not in text and "code execution" not in text
    assert "a shell" in text
