"""A paste at the ``chat`` prompt is one message (gh #280), and a rejected plain question is False (langstage #276)."""

from __future__ import annotations

import os
import re
import sys
import time

import pytest
from click.testing import CliRunner
from langstage_core.resume import answer_value

from langstage_hermes import cli, prompt

ECHO_AGENT = """
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph

def reply(state):
    return {"messages": [AIMessage(f"GOT {state['messages'][-1].content!r}")]}

g = StateGraph(MessagesState)
g.add_node("reply", reply)
g.add_edge(START, "reply")
g.add_edge("reply", END)
graph = g.compile()
"""


def feed(monkeypatch, *bursts):
    """Each burst is the lines a terminal delivers together."""
    queue = [(line, i < len(burst) - 1) for burst in bursts for i, line in enumerate(burst)]
    state = {"more": False}

    def fake_input(_prompt=""):
        if not queue:
            raise EOFError
        line, state["more"] = queue.pop(0)
        return line

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(prompt, "stdin_has_pending", lambda *a: state["more"])


def test_a_paste_is_one_message(monkeypatch):
    feed(monkeypatch, ["Is this rude?", "Hi team,", "/yolo", "", "    indented", ""], ["next"])
    assert prompt.read_message() == ("Is this rude?\nHi team,\n/yolo\n\n    indented", True)
    assert prompt.read_message() == ("next", False)


def test_a_bracketed_paste_in_one_line_is_multiline(monkeypatch):
    feed(monkeypatch, ["/yolo\nplease"])
    assert prompt.read_message() == ("/yolo\nplease", True)


@pytest.mark.parametrize(
    "bursts, expected",
    [
        ([["  /help "]], ("/help", False)),
        ([['"""first'], ["/yolo"], ['last"""']], ("first\n/yolo\nlast", True)),
        ([['"""one"""']], ("one", True)),
        ([['"""doc', 'string"""']], ('"""doc\nstring"""', True)),
    ],
)
def test_commands_and_blocks(monkeypatch, bursts, expected):
    feed(monkeypatch, *bursts)
    assert prompt.read_message() == expected


def test_chat_sends_the_paste_once_and_runs_no_command(monkeypatch, tmp_path):
    spec = tmp_path / "echo_agent.py"
    spec.write_text(ECHO_AGENT, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    feed(monkeypatch, ["Is this rude?", "/yolo", "Delete it."], ["/quit"])
    result = CliRunner().invoke(cli.cli, ["chat", "-a", f"{spec}:graph"])
    assert result.exit_code == 0, result.output
    assert result.output.count("GOT ") == 1
    assert "GOT 'Is this rude?\\n/yolo\\nDelete it.'" in result.output
    assert "yolo = True" not in result.output


def test_piped_lines_stay_separate_turns(monkeypatch, tmp_path):
    spec = tmp_path / "echo_agent.py"
    spec.write_text(ECHO_AGENT, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    result = CliRunner().invoke(cli.cli, ["chat", "-a", f"{spec}:graph"], input="one\ntwo\n/quit\n")
    assert "GOT 'one'" in result.output and "GOT 'two'" in result.output


def test_rejecting_a_plain_question_is_false(monkeypatch):
    # `if interrupt({"action": "send"}): send()` ran on a reject: the answer was a dict.
    value = {"action": "send", "to": "a@example.org"}
    frame = {"action_requests": [value], "allowed_decisions": ["approve", "reject"]}
    for typed, expected in (("n", False), ("too early", False), ("y", True)):
        monkeypatch.setattr("builtins.input", lambda *_a, _t=typed: _t)
        assert answer_value(cli._ask_review(frame)["resume"], value) is expected


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX terminal")
def test_paste_and_arrow_keys_on_a_real_terminal(tmp_path):
    import pty
    import select

    (tmp_path / "echo_agent.py").write_text(ECHO_AGENT, encoding="utf-8")
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(tmp_path)
        os.environ.update(HERMES_HOME=str(tmp_path / "home"), TERM="xterm")
        code = "from langstage_hermes.cli import cli; cli()"
        os.execv(sys.executable, [sys.executable, "-c", code, "chat", "-a", "echo_agent.py:graph"])
    out = ""

    def read_until(text, start=0, timeout=60):
        nonlocal out
        end = time.time() + timeout
        while text not in out[start:]:
            assert time.time() < end, out
            if select.select([fd], [], [], 0.5)[0]:
                out += os.read(fd, 65536).decode("utf-8", "replace")

    try:
        read_until("> ")
        time.sleep(0.5)
        os.write(fd, b"Is this rude?\nHi team,\n/yolo\nDelete it.\n")
        read_until("GOT ")
        read_until("> ", start=out.rindex("GOT "))
        time.sleep(0.5)
        seen = len(out)
        os.write(fd, b"helo\x1b[Dl\n")
        read_until("GOT ", start=seen)
        time.sleep(0.5)
        os.write(fd, b"/quit\n")
        os.waitpid(pid, 0)
    finally:
        os.close(fd)
    text = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", out)
    assert "GOT 'Is this rude?\\nHi team,\\n/yolo\\nDelete it.'" in text
    assert "yolo = True" not in text
    assert "GOT 'hello'" in text
