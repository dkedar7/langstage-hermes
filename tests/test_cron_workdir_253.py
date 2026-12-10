"""A cron job runs in the directory it was created in (gh #253).

``workdir`` was never recorded or read, so a job's file tools were rooted at the cwd
of whichever process ran the tick (the daemon, ``run-due``, a crontab), usually
``~`` or ``/``, not the project the job was created from.
"""

import json
import os
import sys

import pytest
from click.testing import CliRunner
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import langstage_hermes.agent as A
from langstage_hermes.cli import cli as main
from langstage_hermes.cron import jobs, scheduler


class _Fake(GenericFakeChatModel):
    def bind_tools(self, tools, **kw):
        return self


def _fake():
    return _Fake(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "/report.txt", "content": "summary"}, "id": "c1"}
                    ],
                ),
                AIMessage(content="done"),
            ]
            + [AIMessage(content="ok")] * 20
        )
    )


@pytest.fixture
def dirs(tmp_hermes_home, tmp_path, monkeypatch):
    monkeypatch.delenv("LANGSTAGE_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("DEEPAGENT_WORKSPACE_ROOT", raising=False)
    import langstage_core.host.workspace as ws

    monkeypatch.setattr(ws, "_ACTIVE", None)  # no in-process workspace from an earlier test
    real = A.create_hermes_agent
    monkeypatch.setattr(
        A, "create_hermes_agent", lambda cfg=None, **kw: real(cfg, model=_fake(), aux_model=_fake(), **kw)
    )
    proj, other = tmp_path / "proj", tmp_path / "elsewhere"
    proj.mkdir()
    other.mkdir()
    return proj, other


def test_the_job_writes_where_it_was_created(dirs, monkeypatch):
    proj, other = dirs
    monkeypatch.chdir(proj)
    job = jobs.create_job("Summarize this repo into report.txt", "30m")
    assert job["workdir"] == str(proj.resolve())
    monkeypatch.chdir(other)  # the daemon / run-due runs somewhere else
    res = scheduler.run_job(jobs.get_job(job["id"]))
    assert res["success"], res
    assert (proj / "report.txt").exists()
    assert not (other / "report.txt").exists()


def test_the_active_workspace_wins_over_cwd(dirs, monkeypatch):
    proj, other = dirs
    monkeypatch.chdir(other)
    monkeypatch.setenv("LANGSTAGE_WORKSPACE_ROOT", str(proj))
    job = jobs.create_job("x", "30m")
    assert job["workdir"] == str(proj.resolve())


def test_an_explicit_workdir_is_made_absolute(dirs, monkeypatch):
    proj, other = dirs
    monkeypatch.chdir(proj.parent)
    assert jobs.create_job("x", "30m", workdir="elsewhere")["workdir"] == str(other.resolve())


def test_a_missing_workdir_fails_the_job(dirs, monkeypatch):
    proj, other = dirs
    gone = proj / "gone"
    gone.mkdir()
    job = jobs.create_job("Summarize", "30m", workdir=str(gone))
    gone.rmdir()
    monkeypatch.chdir(other)
    res = scheduler.run_job(jobs.get_job(job["id"]))
    assert not res["success"]
    assert "workdir missing" in res["error"] and str(gone) in res["error"]
    assert not (other / "report.txt").exists()


def test_an_old_job_without_workdir_keeps_running_in_cwd(dirs, monkeypatch):
    _proj, other = dirs
    job = jobs.create_job("Summarize", "30m")
    stored = jobs.get_job(job["id"])
    stored["workdir"] = None
    monkeypatch.chdir(other)
    res = scheduler.run_job(stored)
    assert res["success"], res
    assert (other / "report.txt").exists()


def test_a_script_job_runs_in_its_workdir(dirs, monkeypatch, tmp_hermes_home):
    proj, other = dirs
    script = proj / "where.py"
    script.write_text("import os; print(os.getcwd())\n", encoding="utf-8")
    monkeypatch.chdir(proj)
    job = jobs.create_job(None, "30m", script=str(script), no_agent=True)
    monkeypatch.chdir(other)
    out = scheduler._run_script(str(script), cwd=scheduler._job_workdir(jobs.get_job(job["id"]))[0])
    assert out[0] and os.path.samefile(out[1].strip(), proj)
    assert sys.executable  # the script ran under this interpreter


def test_cli_create_records_and_lists_the_workdir(dirs, monkeypatch):
    proj, other = dirs
    monkeypatch.chdir(other)
    r = CliRunner().invoke(
        main, ["cron", "create", "--prompt", "p", "--schedule", "30m", "--workdir", str(proj), "--json"]
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["workdir"] == str(proj.resolve())
    r = CliRunner().invoke(main, ["cron", "list"])
    assert f"dir={proj.resolve()}" in r.output
    r = CliRunner().invoke(main, ["cron", "list", "--json"])
    assert json.loads(r.output)["jobs"][0]["workdir"] == str(proj.resolve())


def test_cli_create_rejects_a_missing_workdir(dirs):
    proj, _ = dirs
    r = CliRunner().invoke(
        main, ["cron", "create", "--prompt", "p", "--schedule", "30m", "--workdir", str(proj / "nope")]
    )
    assert r.exit_code != 0
