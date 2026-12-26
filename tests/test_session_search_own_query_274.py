"""gh #274: session_search never said "no match".

The recorder saves the assistant message holding the tool call before the tool runs,
so the live session always matched its own query; it was then filtered out after the
fetch and the tool said the matches were "already in context".
"""

from __future__ import annotations

from pathlib import Path

import pytest

from langstage_hermes.search.session_search import run_session_search
from langstage_hermes.store.sqlite_fts import SqliteFtsStore


@pytest.fixture
def store(tmp_hermes_home: Path) -> SqliteFtsStore:
    s = SqliteFtsStore()
    try:
        yield s
    finally:
        s.close()


def _own_call(store: SqliteFtsStore, sid: str, query: str) -> None:
    store.ensure_session(sid, source="user")
    store.record_message(sid, "user", "what did we decide about billing?")
    store.record_message(sid, "assistant", "", tool_calls=[
        {"id": "c0", "name": "session_search", "args": {"query": query}}])


def test_a_query_found_only_in_its_own_call_is_no_match(store):
    _own_call(store, "live", "quokka marmalade")
    out = run_session_search(store, query="quokka marmalade", current_session_id="live")
    assert "No matching sessions found." in out
    assert "already in context" not in out


def test_the_live_session_does_not_crowd_out_an_older_match(store):
    # More than the 50-row fetch of matches in the live session: filtering after the
    # fetch left nothing, though an earlier session matches.
    store.ensure_session("old", source="user", title="Billing")
    store.record_message("old", "user", "we chose invoice billing monthly")
    _own_call(store, "live", "invoice billing")
    for i in range(60):
        store.record_message("live", "assistant", f"invoice billing note {i}")
    out = run_session_search(store, query="invoice billing", current_session_id="live")
    assert "old" in out and "No matching" not in out
    assert "`live`" not in out


def test_a_child_session_of_the_live_one_is_left_out_too(store):
    _own_call(store, "live", "zebra ledger")
    store.ensure_session("live-child", source="user", parent_session_id="live")
    store.record_message("live-child", "user", "zebra ledger again")
    out = run_session_search(store, query="zebra ledger", current_session_id="live")
    assert "No matching sessions found." in out
