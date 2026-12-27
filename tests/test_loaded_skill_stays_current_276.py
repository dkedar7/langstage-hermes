"""A loaded skill is sent as it is now, not as it was when viewed (gh #276)."""

from __future__ import annotations

import pytest
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from langstage_hermes import hermes_middleware
from langstage_hermes.skills.prompt import clear_prompt_cache


def _call(tool, **args):
    return AIMessage("", tool_calls=[{"name": tool, "args": args, "id": f"c-{tool}-{args.get('action', '')}"}])


class _Scripted(BaseChatModel):
    script: list = Field(default_factory=list)
    prompts: list = Field(default_factory=list)

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.prompts.append(str(messages[0].content))
        return ChatResult(generations=[ChatGeneration(message=self.script[len(self.prompts) - 1])])


@pytest.fixture
def skill_md(tmp_hermes_home):
    clear_prompt_cache()
    path = tmp_hermes_home / "skills" / "release-notes" / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(
        "---\nname: release-notes\ndescription: Write release notes.\n---\nList NEW FEATURES first.\n",
        encoding="utf-8",
    )
    yield path
    clear_prompt_cache()


def _session(*script):
    model = _Scripted(script=list(script), prompts=[])
    agent = create_agent(
        model, system_prompt="hi", middleware=[*hermes_middleware(aux_model=model)], checkpointer=InMemorySaver()
    )

    def turn(text):
        """Run one turn; return the loaded-skills block its last model call was sent."""
        agent.invoke({"messages": [("user", text)]}, {"configurable": {"thread_id": "1"}})
        return model.prompts[-1].partition("## Loaded skills")[2]

    return turn


VIEW = _call("skill_view", name="release-notes")


def test_the_agents_own_patch_and_delete_show_at_once(skill_md):
    turn = _session(
        VIEW,
        AIMessage("done"),
        _call("skill_manage", action="patch", name="release-notes", old_str="NEW FEATURES", new_str="BREAKING CHANGES"),
        AIMessage("updated"),
        _call("skill_manage", action="delete", name="release-notes"),
        AIMessage("deleted"),
    )
    assert "NEW FEATURES" in turn("write release notes")
    patched = turn("breaking changes go first")
    assert "BREAKING CHANGES" in patched and "NEW FEATURES" not in patched
    assert turn("delete that skill") == ""


def test_a_change_made_elsewhere_shows_on_the_next_turn(skill_md):
    # The reflection review runs as a separate agent; the conversation never sees its call.
    turn = _session(VIEW, AIMessage("done"), AIMessage("again"))
    turn("write release notes")
    skill_md.write_text(skill_md.read_text(encoding="utf-8").replace("NEW FEATURES", "FIXES"), encoding="utf-8")
    assert "List FIXES first." in turn("same again")


def test_a_file_broken_mid_edit_keeps_the_viewed_text(skill_md):
    turn = _session(VIEW, AIMessage("done"), AIMessage("again"))
    turn("write release notes")
    skill_md.write_text("---\nname: [unclosed\n---\nhalf an edit", encoding="utf-8")
    assert "List NEW FEATURES first." in turn("same again")
