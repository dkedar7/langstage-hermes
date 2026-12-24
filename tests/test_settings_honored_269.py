"""Every documented setting does something (gh #269).

SPEC §2 and ``--show-config`` listed 12 settings that nothing outside ``config.py``
read. Three are now wired (``compression.enabled``, ``model.max_tokens``,
``model.context_length``); the other nine were removed, and a file that still sets
one is told it has no effect. A guard test keeps a new field from going unread.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from langstage_hermes import HermesConfig, create_hermes_agent
from langstage_hermes.compression import HermesCompressionMiddleware
from langstage_hermes.config import RETIRED_TOML_KEYS, _format_unknown_key_note, hermes_unknown_toml_keys
from langstage_hermes.demo import _close_agent_resources

SRC = Path(__file__).resolve().parents[1] / "src" / "langstage_hermes"

# Read inside config.py itself (``skills_filter_config``), which is their reader.
_READ_IN_CONFIG = {"skills_disabled", "skills_platform_disabled"}


def test_every_hermes_setting_has_a_reader():
    from langstage_core.host.config import HostConfig

    base = {f.name for f in dataclasses.fields(HostConfig)}
    text = "\n".join(p.read_text(encoding="utf-8") for p in SRC.rglob("*.py") if p.name != "config.py")
    unread = [
        f.name
        for f in dataclasses.fields(HermesConfig)
        if f.name not in base and f.name not in _READ_IN_CONFIG and not re.search(rf"\b{f.name}\b", text)
    ]
    assert unread == [], f"settings nothing reads (wire them or drop them): {unread}"


class _Fake(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kw: Any) -> Any:
        return self


def _build(home: Path, **overrides: Any) -> Any:
    ws = home / "ws"
    ws.mkdir(exist_ok=True)
    cfg = HermesConfig.resolve(use_toml=False, overrides=overrides)
    model = _Fake(messages=iter([AIMessage("ok")] * 5))
    return create_hermes_agent(cfg, workspace=ws, model=model, aux_model=model)


_BUILT: list[Any] = []


@pytest.fixture(autouse=True)
def _capture_middleware(monkeypatch):
    """Record the middleware list create_hermes_agent hands to create_agent."""
    import langchain.agents as la

    real = la.create_agent
    _BUILT.clear()

    def spy(*a: Any, **kw: Any) -> Any:
        if kw.get("middleware"):  # the main agent (the review graph has none)
            _BUILT[:] = kw["middleware"]
        return real(*a, **kw)

    monkeypatch.setattr(la, "create_agent", spy)
    yield


def test_compression_enabled_false_leaves_compression_out(tmp_hermes_home: Path):
    agent = _build(tmp_hermes_home, compression_enabled=False)
    try:
        assert not any(isinstance(m, HermesCompressionMiddleware) for m in _BUILT)
    finally:
        _close_agent_resources(agent)


def test_compression_on_by_default(tmp_hermes_home: Path):
    agent = _build(tmp_hermes_home)
    try:
        assert any(isinstance(m, HermesCompressionMiddleware) for m in _BUILT)
    finally:
        _close_agent_resources(agent)


def test_context_length_sets_the_compression_window(tmp_hermes_home: Path):
    agent = _build(tmp_hermes_home, model_context_length=32_000, compression_threshold=0.5)
    try:
        (mw,) = [m for m in _BUILT if isinstance(m, HermesCompressionMiddleware)]
        assert mw.context_length == 32_000
        assert mw.threshold_tokens == 16_000
    finally:
        _close_agent_resources(agent)


def test_max_tokens_reaches_the_main_model(tmp_hermes_home: Path, monkeypatch):
    import langchain.chat_models as lcm

    seen: list[tuple[str, dict]] = []

    def fake_init(model_id: str, **kw: Any) -> Any:
        seen.append((model_id, kw))
        return _Fake(messages=iter([AIMessage("ok")] * 5))

    monkeypatch.setattr(lcm, "init_chat_model", fake_init)
    cfg = HermesConfig.resolve(
        use_toml=False, overrides={"model_max_tokens": 123, "model_default": "openai:main", "model_aux": "openai:aux"}
    )
    ws = tmp_hermes_home / "ws"
    ws.mkdir()
    agent = create_hermes_agent(cfg, workspace=ws)
    try:
        assert ("openai:main", {"max_tokens": 123}) in seen
        assert ("openai:aux", {}) in seen  # the summariser/review model keeps its own default
    finally:
        _close_agent_resources(agent)


def test_max_tokens_unset_passes_nothing(tmp_hermes_home: Path, monkeypatch):
    import langchain.chat_models as lcm

    seen: list[dict] = []
    monkeypatch.setattr(
        lcm, "init_chat_model", lambda model_id, **kw: seen.append(kw) or _Fake(messages=iter([AIMessage("ok")] * 5))
    )
    ws = tmp_hermes_home / "ws"
    ws.mkdir()
    cfg = HermesConfig.resolve(use_toml=False, overrides={"model_default": "openai:main", "model_aux": "openai:aux"})
    agent = create_hermes_agent(cfg, workspace=ws)
    try:
        assert seen and all(kw == {} for kw in seen)
    finally:
        _close_agent_resources(agent)


@pytest.mark.parametrize("dotted", sorted(RETIRED_TOML_KEYS))
def test_retired_key_is_named_as_having_no_effect(dotted: str):
    section, leaf = dotted.split(".")
    found = hermes_unknown_toml_keys([(Path("langstage-hermes.toml"), {section: {leaf: 1}})])
    assert found == [(Path("langstage-hermes.toml"), dotted, None)]
    note = _format_unknown_key_note(Path("langstage-hermes.toml"), dotted, None)
    assert "has no effect" in note and "Did you mean" not in note


def test_retired_fields_are_gone_from_show_config():
    out = HermesConfig.resolve(use_toml=False).describe()
    for name in ("api_max_retries", "max_spawn_depth", "prune_builtins", "tool_use_enforcement"):
        assert name not in out
