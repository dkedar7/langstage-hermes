"""Notes recall keeps code blocks whole (gh #282) and skips blank headings (gh #283)."""

from langstage_hermes.plugins.builtin.markdown_provider import (
    MarkdownProvider,
    _split_into_sections,
    search_notes,
)

SERVICES = """# Payments service

## Roll back a release

```bash
# 1. freeze writes first, or orders are lost
payments-ctl freeze
# 2. roll back
payments-ctl rollback
```

## Verify

Error rate under 1% for 10 minutes.
"""

RUNBOOK = """# etcdNoLeader

## Meaning

The etcd cluster has no leader.

## Diagnosis

### Control plane nodes

Check that every control plane node is up.

## Mitigation

### Disaster and recovery

Restore quorum from the last snapshot: `etcdctl snapshot restore backup.db`.
"""


def test_a_comment_in_a_code_block_is_not_a_heading():
    rollback, verify = _split_into_sections(SERVICES)
    assert rollback.startswith("# Payments service\n## Roll back a release")
    assert rollback.endswith("payments-ctl rollback\n```") and "payments-ctl freeze" in rollback
    assert verify.startswith("# Payments service\n## Verify")


def test_fences_nest_and_close_as_in_markdown():
    text = "# A\n\n````md\n```\n# not a heading\n```\n# nor this\n````\n\n# B\n\ntext\n\n~~~\n# open\n"
    a, b = _split_into_sections(text)
    assert a.startswith("# A") and "# nor this" in a
    assert b.startswith("# B") and b.endswith("# open")
    # An inline ```code``` span on its own line opens nothing.
    assert len(_split_into_sections("```x```\n\n# A\n\ntext")) == 2


def test_searching_a_runbook_by_name_returns_its_steps(tmp_path):
    (tmp_path / "etcd.md").write_text(RUNBOOK, encoding="utf-8")
    found = search_notes("etcdNoLeader", tmp_path)
    assert len(found) == 3
    assert any("etcdctl snapshot restore" in s and "## Mitigation" in s for s in found)
    assert any("every control plane node is up" in s for s in found)


def test_a_heading_that_is_the_whole_note_is_kept_but_ranked_last(tmp_path):
    (tmp_path / "a.md").write_text("# Deploy\n\n## Call Ana before a deploy\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# Deploy guide\n\nRun the deploy script, then watch it.\n", encoding="utf-8")
    first, last = search_notes("deploy", tmp_path)
    assert "Run the deploy script" in first and "Call Ana" in last


def test_recall_says_when_more_sections_match(tmp_path):
    (tmp_path / "etcd.md").write_text(RUNBOOK, encoding="utf-8")
    *shown, note = MarkdownProvider(notes_dir=tmp_path, limit=2).recall("etcdNoLeader")
    assert len(shown) == 2 and note.startswith("(1 more matching section")
    assert len(MarkdownProvider(notes_dir=tmp_path).recall("etcdNoLeader")) == 3
