"""gh #273: a skill's support files were out of the agent's reach.

``skill_view`` returned only SKILL.md, ``read_file`` is rooted at the workspace, and
``skill_manage(write_file)`` dropped an extra ``path`` and replaced SKILL.md's body
with the reference text while reporting success.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from click.testing import CliRunner
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from langstage_hermes.agent import create_hermes_agent
from langstage_hermes.cli import cli

SKILL = (
    "---\nname: incident-report\ndescription: Write an incident report in our house format.\n---\n\n"
    "# Incident report\n\nRead `references/template.md` and fill in every section.\n"
)
FM = {"name": "incident-report", "description": "Write an incident report in our house format."}


class _M(GenericFakeChatModel):
    def bind_tools(self, tools, **kw):
        return self


@pytest.fixture
def skill_dir(tmp_hermes_home: Path, tmp_path: Path) -> Path:
    src = tmp_path / "incident-report"
    (src / "references").mkdir(parents=True)
    (src / "SKILL.md").write_text(SKILL, encoding="utf-8")
    (src / "references" / "template.md").write_text("SECTIONS: Impact, Timeline, Owner\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["skills", "install", str(src)])
    assert result.exit_code == 0, result.output
    return Path(os.environ["HERMES_HOME"]) / "skills" / "incident-report"


def _run(tmp_path: Path, calls: list[tuple[str, dict]]) -> list[dict]:
    msgs = [AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": f"c{i}"}]) for i, (n, a) in enumerate(calls)]
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    g = create_hermes_agent(model=_M(messages=iter([*msgs, AIMessage(content="ok")])), workspace=str(ws))
    out = g.invoke({"messages": [{"role": "user", "content": "x"}]}, {"configurable": {"thread_id": "t"}})
    return [json.loads(m.content) for m in out["messages"] if m.type == "tool"]


def test_skill_view_lists_and_reads_support_files(skill_dir, tmp_path):
    view, ref, missing, escape = _run(
        tmp_path,
        [
            ("skill_view", {"name": "incident-report"}),
            ("skill_view", {"name": "incident-report", "file_path": "references/template.md"}),
            ("skill_view", {"name": "incident-report", "file_path": "references/nope.md"}),
            ("skill_view", {"name": "incident-report", "file_path": "../../config.toml"}),
        ],
    )
    assert view["support_files"] == ["references/template.md"]
    assert ref["success"] and ref["content"].startswith("SECTIONS: Impact")
    assert missing["success"] is False and "references/template.md" in missing["error"]
    assert escape["success"] is False


def test_write_file_with_a_path_writes_that_file_and_leaves_skill_md(skill_dir, tmp_path):
    (res,) = _run(
        tmp_path,
        [
            (
                "skill_manage",
                {
                    "action": "write_file",
                    "name": "incident-report",
                    "path": "references/oncall.md",
                    "body": "On-call pager: 555",
                    "frontmatter_data": FM,
                },
            )
        ],
    )
    assert res["success"], res
    assert (skill_dir / "references" / "oncall.md").read_text(encoding="utf-8") == "On-call pager: 555"
    assert (skill_dir / "SKILL.md").read_text(encoding="utf-8") == SKILL


def test_a_support_write_outside_the_support_dirs_is_refused(skill_dir, tmp_path):
    to_skill_md, outside, other_action = _run(
        tmp_path,
        [
            ("skill_manage", {"action": "write_file", "name": "incident-report", "file_path": "SKILL.md", "body": "x"}),
            (
                "skill_manage",
                {"action": "write_file", "name": "incident-report", "file_path": "references/../../evil.md", "body": "x"},
            ),
            (
                "skill_manage",
                {
                    "action": "patch",
                    "name": "incident-report",
                    "file_path": "references/template.md",
                    "old_str": "SECTIONS",
                    "new_str": "PARTS",
                },
            ),
        ],
    )
    assert not to_skill_md["success"] and not outside["success"] and not other_action["success"]
    assert (skill_dir / "SKILL.md").read_text(encoding="utf-8") == SKILL
    assert not (skill_dir.parent / "evil.md").exists()
    assert "SECTIONS" in (skill_dir / "references" / "template.md").read_text(encoding="utf-8")


def test_a_support_write_is_audited_and_can_be_rolled_back(skill_dir, tmp_path):
    (res,) = _run(
        tmp_path,
        [
            (
                "skill_manage",
                {
                    "action": "write_file",
                    "name": "incident-report",
                    "file_path": "references/template.md",
                    "body": "SECTIONS: changed",
                },
            )
        ],
    )
    assert res["success"], res
    log = CliRunner().invoke(cli, ["audit", "log", "--skill", "incident-report", "--json"])
    rows = json.loads(log.output)
    rows = rows if isinstance(rows, list) else rows.get("mutations", rows.get("rows", []))
    row = next(r for r in rows if r["action"] == "write_file")
    assert row["skill_path"].replace("\\", "/").endswith("references/template.md")
    back = CliRunner().invoke(cli, ["audit", "rollback", "incident-report", str(row["id"]), "--yes"])
    assert back.exit_code == 0, back.output
    assert (skill_dir / "references" / "template.md").read_text(encoding="utf-8").startswith("SECTIONS: Impact")
    assert (skill_dir / "SKILL.md").read_text(encoding="utf-8") == SKILL
