"""`cron create` honors `[workspace] root` from the toml (gh #255)."""

import json

import pytest
from click.testing import CliRunner

from langstage_hermes.cli import cli as main


@pytest.fixture
def proj(tmp_hermes_home, tmp_path, monkeypatch):
    monkeypatch.delenv("LANGSTAGE_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("DEEPAGENT_WORKSPACE_ROOT", raising=False)
    import langstage_core.host.workspace as ws

    monkeypatch.setattr(ws, "_ACTIVE", None)
    p = tmp_path / "proj"
    (p / "src").mkdir(parents=True)
    monkeypatch.chdir(p)
    return p


def _create(*extra):
    r = CliRunner().invoke(main, ["cron", "create", "--prompt", "p", "--schedule", "@daily", "--json", *extra])
    assert r.exit_code == 0, r.output
    return json.loads(r.output)["workdir"]


def test_a_relative_toml_root_is_the_job_directory(proj):
    (proj / "langstage-hermes.toml").write_text('[workspace]\nroot = "src"\n')
    assert _create() == str((proj / "src").resolve())


def test_an_absolute_toml_root_is_the_job_directory(proj, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (proj / "langstage-hermes.toml").write_text(f'[workspace]\nroot = "{ws.as_posix()}"\n')
    assert _create() == str(ws.resolve())


def test_the_env_var_still_wins_over_the_toml(proj, monkeypatch, tmp_path):
    (proj / "langstage-hermes.toml").write_text('[workspace]\nroot = "src"\n')
    env = tmp_path / "envroot"
    env.mkdir()
    monkeypatch.setenv("LANGSTAGE_WORKSPACE_ROOT", str(env))
    assert _create() == str(env.resolve())


def test_explicit_workdir_wins_over_the_toml(proj, tmp_path):
    (proj / "langstage-hermes.toml").write_text('[workspace]\nroot = "src"\n')
    other = tmp_path / "other"
    other.mkdir()
    assert _create("--workdir", str(other)) == str(other.resolve())


def test_no_toml_is_the_current_directory(proj):
    assert _create() == str(proj.resolve())


# ── a workspace root that doesn't exist yet (gh #259) ────────────────


def test_a_missing_toml_root_is_created(proj):
    (proj / "langstage-hermes.toml").write_text('[workspace]\nroot = "work"\n')
    assert _create() == str((proj / "work").resolve())
    assert (proj / "work").is_dir()


def test_a_missing_env_root_is_created(proj, monkeypatch, tmp_path):
    monkeypatch.setenv("LANGSTAGE_WORKSPACE_ROOT", str(tmp_path / "nope" / "deeper"))
    assert _create() == str((tmp_path / "nope" / "deeper").resolve())
    assert (tmp_path / "nope" / "deeper").is_dir()


def test_a_root_that_is_a_file_is_a_usage_error(proj):
    (proj / "work").write_text("not a dir")
    (proj / "langstage-hermes.toml").write_text('[workspace]\nroot = "work"\n')
    r = CliRunner().invoke(main, ["cron", "create", "--prompt", "p", "--schedule", "@daily", "--json"])
    assert r.exit_code == 64, r.output
    assert "can't be created" in json.loads(r.output)["error"]
