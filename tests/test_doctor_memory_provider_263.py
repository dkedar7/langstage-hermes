"""gh #263: ``doctor`` and ``verify`` fail when ``memory.provider`` isn't registered.

A typo (``markdwon``), the wrong case (``Markdown``) or an unshipped provider makes
the agent fall back to the no-op provider, so it never gets ``memory_recall`` and
never recalls the notes. ``doctor`` and ``verify`` used to report ready anyway.
An unset provider (the default) still passes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from langstage_hermes.cli import cli
from langstage_hermes.config import HermesConfig
from langstage_hermes.tools.toolsets import memory_provider_problem, recall_off_reason


def _isolate(monkeypatch, tmp_path: Path, provider: str | None) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    for k in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "LANGSTAGE_HERMES_MODEL_DEFAULT",
        "DEEPAGENT_HERMES_MODEL_DEFAULT",
        "LANGSTAGE_HERMES_MODEL_AUX",
        "DEEPAGENT_HERMES_MODEL_AUX",
        "LANGSTAGE_HERMES_HOME",
        "DEEPAGENT_HERMES_HOME",
        "DEEPAGENT_HERMES_MEMORY_PROVIDER",
    ):
        monkeypatch.delenv(k, raising=False)
    # A placeholder key gets doctor/verify past the key check; nothing calls a model.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-placeholder")
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    if provider is None:
        monkeypatch.delenv("LANGSTAGE_HERMES_MEMORY_PROVIDER", raising=False)
    else:
        monkeypatch.setenv("LANGSTAGE_HERMES_MEMORY_PROVIDER", provider)


BAD = ["markdwon", "Markdown", "honcho", " markdown"]


@pytest.mark.parametrize("name", BAD)
def test_doctor_fails_on_an_unregistered_provider(monkeypatch, tmp_path, name):
    _isolate(monkeypatch, tmp_path, name)
    r = CliRunner().invoke(cli, ["doctor"])
    assert r.exit_code == 1, r.output
    assert f"memory.provider = {name!r} is not a registered provider (available: markdown)" in r.output
    assert "memory.provider: memory.provider" not in r.output  # not prefixed twice
    assert "FAIL" in r.output


def test_doctor_json_ok_is_false_with_the_same_message(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path, "markdwon")
    r = CliRunner().invoke(cli, ["doctor", "--json"])
    assert r.exit_code == 1
    data = json.loads(r.output)
    assert data["ok"] is False
    check = {c["name"]: c for c in data["checks"]}["memory_provider"]
    assert check["ok"] is False and "'markdwon' is not a registered provider" in check["detail"]


def test_doctor_passes_with_a_registered_provider(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path, "markdown")
    r = CliRunner().invoke(cli, ["doctor", "--json"])
    data = json.loads(r.output)
    check = {c["name"]: c for c in data["checks"]}["memory_provider"]
    assert check == {"name": "memory_provider", "ok": True, "detail": "markdown (registered)"}
    assert data["ok"] is (r.exit_code == 0)
    assert all(c["ok"] for c in data["checks"] if c["name"] == "memory_provider")


def test_doctor_has_no_memory_row_when_the_provider_is_unset(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path, None)
    r = CliRunner().invoke(cli, ["doctor", "--json"])
    data = json.loads(r.output)
    assert "memory_provider" not in {c["name"] for c in data["checks"]}


def test_verify_fails_before_building_the_agent(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path, "markdwon")
    built = []
    monkeypatch.setattr("langstage_hermes.agent.create_hermes_agent", lambda *a, **k: built.append(1))
    r = CliRunner().invoke(cli, ["verify"])
    assert r.exit_code != 0, r.output
    assert "✗ memory.provider = 'markdwon' is not a registered provider (available: markdown)" in r.output
    assert "PASS" not in r.output and not built


def test_verify_json_reports_it_and_skips_the_live_call(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path, "Markdown")
    r = CliRunner().invoke(cli, ["verify", "--json"])
    assert r.exit_code != 0
    data = json.loads(r.output)
    assert data["ok"] is False
    checks = {c["name"]: c for c in data["checks"]}
    assert checks["memory_provider"]["ok"] is False
    assert "'Markdown' is not a registered provider" in checks["memory_provider"]["detail"]
    assert checks["round_trip"]["detail"] == "skipped — preflight failed"  # no model call


def test_the_helper_matches_what_tools_prints(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path, "markdwon")
    cfg = HermesConfig.resolve()
    assert memory_provider_problem(cfg) == recall_off_reason(cfg)
    monkeypatch.setenv("LANGSTAGE_HERMES_MEMORY_PROVIDER", "markdown")
    assert memory_provider_problem(HermesConfig.resolve()) is None
    monkeypatch.delenv("LANGSTAGE_HERMES_MEMORY_PROVIDER")
    assert memory_provider_problem(HermesConfig.resolve()) is None
