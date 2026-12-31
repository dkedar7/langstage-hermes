"""``overrides={"hermes_home": ...}`` gives an agent a home of its own (gh #285).

Two people, two homes, one process: nothing one agent saves may reach the other
through memory, session search, skills or a review, and nothing may land in the
environment's ``HERMES_HOME``, which both would share. Keyless: scripted models only.
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
import re
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from langstage_hermes import HermesConfig, create_hermes_agent, hermes_middleware
from langstage_hermes.curator import CuratorMiddleware
from langstage_hermes.demo import _ScriptedModel
from langstage_hermes.memory.provider import _REGISTRY, MemoryProvider, register_provider
from langstage_hermes.skills.library import ReadOnlySkillError

PEOPLE = {"alice": "12 Elm St", "bob": "7 Oak Ave"}


class _Person(_ScriptedModel):
    """One person's agent model. "save" and "review" turns write memory and a skill; "look" reads back."""

    who: str
    prompts: list[str] = Field(default_factory=list)

    def _generate(self, messages: list[Any], *a: Any, **k: Any):
        if messages[0].type == "system":
            self.prompts.append(messages[0].text)
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        if any(isinstance(m, ToolMessage) for m in messages[last_human + 1 :]):
            return self._result(AIMessage("Done."))
        text = messages[last_human].text
        if text.startswith("look"):
            calls = [("session_search", {"query": "Elm OR Oak"}), ("skills_list", {}), ("memory", _args("read"))]
        elif text.startswith("chat"):
            return self._result(AIMessage("Hello."))
        else:  # a "save" turn, or the review's own prompt
            where = "review" if not text.startswith("save") else "agent"
            fact = f"{self.who} lives at {PEOPLE[self.who]} ({where})"
            skill = {"action": "create", "name": f"{self.who}-{where}", "description": fact, "body": fact}
            calls = [("memory", _args("add", entry=fact)), ("skill_manage", skill)]
        return self._result(AIMessage("", tool_calls=[{"name": n, "args": a, "id": f"c{i}"} for i, (n, a) in enumerate(calls)]))


def _args(action: str, **kw: Any) -> dict[str, Any]:
    return {"action": action, "target": "user", **kw}


@pytest.fixture
def shared(_sandbox_hermes_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The environment's home. No test here may create it."""
    monkeypatch.chdir(tmp_path)
    return _sandbox_hermes_home


@pytest.fixture
def closing() -> Iterator[list[Any]]:
    made: list[Any] = []
    yield made
    for h in made:
        h.close()


def _cfg(home: Path, **kw: Any) -> HermesConfig:
    return HermesConfig.resolve(overrides={"hermes_home": home, **kw})


def _agent(who: str, home: Path, closing: list[Any], *, full: bool, **kw: Any) -> tuple[Any, _Person]:
    model = _Person(who=who)
    if full:
        agent = create_hermes_agent(_cfg(home, **kw), model=model)
        closing += [agent.langstage_hermes_store, agent.langstage_hermes_library.audit_log]
        return agent, model
    hermes = hermes_middleware(_cfg(home, **kw), aux_model=model)
    closing.append(hermes)
    return create_agent(model, middleware=[*hermes], checkpointer=InMemorySaver()), model


def _turn(text: str, session: str) -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        {"messages": [HumanMessage(text)], "session_id": session},
        {"configurable": {"thread_id": session}},
    )


async def _together(agents: dict[str, Any], text: str, session: str) -> dict[str, Any]:
    outs = await asyncio.gather(*(a.ainvoke(*_turn(f"{text} {PEOPLE[w]}", session)) for w, a in agents.items()))
    return dict(zip(agents, outs, strict=True))


def _threads(agents: dict[str, Any], text: str, session: str) -> dict[str, Any]:
    with ThreadPoolExecutor(2) as pool:
        futures = {w: pool.submit(a.invoke, *_turn(f"{text} {PEOPLE[w]}", session)) for w, a in agents.items()}
        return {w: f.result() for w, f in futures.items()}


@pytest.mark.parametrize("full", [False, True], ids=["middleware", "full-agent"])
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("text", ["save", "chat"], ids=["asked", "review"])
def test_nothing_crosses_between_two_homes(shared: Path, tmp_path: Path, closing, full: bool, mode: str, text: str):
    """Each person saves (or a due review saves for them), then a new conversation looks."""
    run = _threads if mode == "sync" else lambda *a: asyncio.run(_together(*a))
    # "chat" turns save nothing themselves: the memory review, due every turn, does.
    interval = 1 if text == "chat" else 50
    built = {w: _agent(w, tmp_path / w, closing, full=full, memory_nudge_interval=interval) for w in PEOPLE}
    agents = {w: a for w, (a, _) in built.items()}
    env = dict(os.environ)

    run(agents, text, "first")
    for _, model in built.values():
        model.prompts.clear()
    outs = run(agents, "look for", "second")

    by = "review" if text == "chat" else "agent"
    for who, other in (("alice", "bob"), ("bob", "alice")):
        mine, theirs = PEOPLE[who], PEOPLE[other]
        results = {m.name: m.text for m in outs[who]["messages"] if isinstance(m, ToolMessage)}
        assert mine in results["session_search"].replace(">>>", "").replace("<<<", "")
        assert f"{who}-{by}" in results["skills_list"]
        assert mine in results["memory"]
        first_prompt = built[who][1].prompts[0]
        assert f"{who} lives at {mine}" in first_prompt  # the profile
        assert f"- {who}-{by}:" in first_prompt  # the skills index
        for text_seen in (*results.values(), *built[who][1].prompts):
            assert other not in text_seen and theirs.split()[1] not in re.sub(r"`.*?`", "", text_seen)

        home = tmp_path / who
        with sqlite3.connect(home / "state.db") as db:
            audited = {r[0]: r[1] for r in db.execute("select skill_name, source from skill_mutations")}
        db.close()
        assert audited == {"memory:user": by, f"{who}-{by}": by}
        assert (home / "skills" / f"{who}-{by}" / "SKILL.md").is_file()
        for f in home.rglob("*"):
            assert not (f.is_file() and theirs.encode() in f.read_bytes()), f

    assert not shared.exists(), sorted(shared.rglob("*"))
    assert dict(os.environ) == env


def test_everything_else_in_the_home_follows_too(shared: Path, tmp_path: Path, closing):
    """SOUL.md, notes recall, config.toml and the curator's report."""
    home = tmp_path / "alice"
    (home / "memories" / "notes").mkdir(parents=True)
    (home / "memories" / "notes" / "n.md").write_text("# Parking\nLot B\n", encoding="utf-8")
    (home / "SOUL.md").write_text("You are Ada.", encoding="utf-8")
    (home / "config.toml").write_text('[memory]\nprovider = "markdown"\n', encoding="utf-8")
    cfg = _cfg(home)
    assert cfg.memory_provider == "markdown"
    agent, model = _agent("alice", home, closing, full=True)
    agent.invoke(*_turn("chat", "s"))
    assert model.prompts[0].startswith("You are Ada.")
    assert "Lot B" in agent.langstage_hermes_provider.recall("parking")[0]

    hermes = hermes_middleware(cfg, aux_model=model)
    closing.append(hermes)
    curator = next(m for m in hermes if isinstance(m, CuratorMiddleware))
    curator._run_pass({}, 0.0)
    assert list((home / "logs" / "curator").glob("*/run.json"))
    assert not shared.exists()


def test_a_skill_never_goes_to_the_shared_project_folder(shared: Path, tmp_path: Path, closing):
    """`./.langstage-hermes/skills` is read by every home, so an agent with its own home only reads it."""
    project = tmp_path / ".langstage-hermes" / "skills" / "team-style"
    project.mkdir(parents=True)
    md = "---\nname: team-style\ndescription: House style.\n---\n\nBe brief.\n"
    (project / "SKILL.md").write_text(md, encoding="utf-8")
    agent, _ = _agent("alice", tmp_path / "alice", closing, full=False)
    agent.invoke(*_turn("save", "s"))
    assert [d.name for d in project.parent.iterdir()] == ["team-style"]
    library = closing[0].library
    assert library.get("alice-agent").path.is_relative_to(tmp_path / "alice")
    assert library.get("team-style") is not None
    with pytest.raises(ReadOnlySkillError):
        library.delete("team-style")


# ── the config itself ───────────────────────────────────────────────────


def test_without_an_override_the_environment_is_read_on_each_use(shared: Path, tmp_path: Path, monkeypatch, closing):
    cfg = HermesConfig.resolve()
    assert cfg.home_override is None and cfg.hermes_home == shared
    hermes = hermes_middleware(cfg, aux_model=_Person(who="alice"))
    closing.append(hermes)
    monkeypatch.setenv("LANGSTAGE_HERMES_HOME", str(tmp_path / "moved"))
    assert cfg.hermes_home == tmp_path / "moved"
    memory = next(t for m in hermes for t in getattr(m, "tools", []) if t.name == "memory")
    memory.func(action="add", target="user", entry="hello")
    assert (tmp_path / "moved" / "memories" / "USER.md").is_file()


def test_the_override_is_absolute_and_survives_a_copy(shared: Path, tmp_path: Path, monkeypatch):
    cfg = HermesConfig.resolve(overrides={"hermes_home": "homes/alice"})
    monkeypatch.chdir(tmp_path.parent)
    assert cfg.hermes_home == tmp_path / "homes" / "alice"
    assert dataclasses.replace(cfg, memory_nudge_interval=3).hermes_home == cfg.hermes_home
    assert cfg.merge(memory_nudge_interval=3).hermes_home == cfg.hermes_home
    assert HermesConfig.resolve(overrides={"hermes_home": "~/h"}).hermes_home == Path("~/h").expanduser()
    assert "home_override" not in cfg.config_dict()["config"]


@pytest.mark.parametrize("bad", ["", "  ", 5, ["x"]])
def test_a_bad_home_raises_instead_of_using_the_shared_one(shared: Path, bad: Any):
    with pytest.raises(ValueError, match="hermes_home must be a directory path"):
        HermesConfig.resolve(overrides={"hermes_home": bad})


# ── what can't keep to a home says so ───────────────────────────────────


def test_cronjob_is_refused(shared: Path, tmp_path: Path):
    with pytest.raises(ValueError, match="cronjob"):
        hermes_middleware(_cfg(tmp_path / "a"), aux_model=_Person(who="alice"), include="cronjob")
    with pytest.raises(ValueError, match="cronjob"):
        create_hermes_agent(_cfg(tmp_path / "a", cron_agent_tool=True), model=_Person(who="alice"))


def test_a_provider_without_for_home_is_refused(shared: Path, tmp_path: Path, monkeypatch, closing):
    class Remote(MemoryProvider):
        def setup_session(self, session_id, user_id=None): ...
        def recall(self, query, mode="hybrid"):
            return []

        def record_turn(self, role, content): ...
        def teardown(self): ...

    monkeypatch.setitem(_REGISTRY, "remote-285", Remote)
    model = _Person(who="alice")
    with pytest.raises(ValueError, match="Remote doesn't support a hermes_home"):
        hermes_middleware(_cfg(tmp_path / "a", memory_provider="remote-285"), aux_model=model)
    closing.append(hermes_middleware(HermesConfig.resolve(overrides={"memory_provider": "remote-285"}), aux_model=model))

    class Scoped(Remote):
        @classmethod
        def for_home(cls, home):
            made = cls()
            made.home = home
            return made

    register_provider("remote-285", Scoped)
    agent, _ = _agent("alice", tmp_path / "a", closing, full=True, memory_provider="remote-285")
    assert agent.langstage_hermes_provider.home == tmp_path / "a"


def test_chat_does_not_move_an_agent_out_of_its_own_home(shared: Path, tmp_path: Path, closing, capsys):
    """An ``--agent`` spec can return an agent with its own home; the chat's config is the environment's."""
    from langstage_hermes import cli

    agent, _ = _agent("alice", tmp_path / "alice", closing, full=True)
    agent.invoke(*_turn("save", "s"))
    state = {"agent": agent, "cfg": HermesConfig.resolve(), "session_id": "s"}
    cli._slash_memory("", state)
    assert PEOPLE["alice"] in capsys.readouterr().out
    cli._slash_reload("", state)
    assert "its own home" in capsys.readouterr().out
    assert state["agent"] is agent


# ── the README ──────────────────────────────────────────────────────────


def test_readme_examples_run(shared: Path, tmp_path: Path, monkeypatch, closing):
    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Add Hermes to an existing agent", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```python\n(.*?)```", section, re.S)
    assert len(blocks) == 2
    monkeypatch.setattr("langchain.chat_models.init_chat_model", lambda *a, **k: _Person(who="alice"))
    ns: dict[str, Any] = {}
    for block in blocks:
        exec(block, ns)
    assert (tmp_path / "homes" / "alice" / "state.db").is_file()
    assert (tmp_path / "homes" / "bob" / "state.db").is_file()


def test_leaving_out_memory_and_recorder_still_shares_skills(shared: Path, closing):
    """What the README says about ``exclude=`` in one shared home."""

    def ask(exclude: list[str], text: str) -> tuple[Any, _Person]:
        model = _Person(who="alice")
        hermes = hermes_middleware(aux_model=model, exclude=exclude)
        closing.append(hermes)
        return create_agent(model, middleware=[*hermes]).invoke({"messages": [HumanMessage(text)]}), model

    ask(["memory", "recorder"], "save")
    assert not (shared / "memories").exists()
    _, model = ask(["memory", "recorder"], "chat")
    assert "alice lives at" in model.prompts[0]
    _, model = ask(["memory", "recorder", "skills", "reflection"], "chat")
    assert not model.prompts  # no Hermes section in the prompt at all
