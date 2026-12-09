import json
from pathlib import Path

import pytest

from dent.agent import Permissions, ToolError, execute, inside, run_agent_turn


class ScriptedServer:
    """Stands in for ChatServer: returns the scripted replies in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def complete(self, messages, tools=None):
        self.seen.append(list(messages))
        return self.replies.pop(0)


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"id-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def text(reply):
    return {"role": "assistant", "content": reply}


def test_paths_must_stay_inside_the_workspace(tmp_path):
    ws = tmp_path / "project"
    ws.mkdir()
    assert inside(ws, "src/a.py") == (ws / "src" / "a.py").resolve()
    assert inside(ws, ".") == ws.resolve()
    with pytest.raises(ToolError):
        inside(ws, "../secret.txt")
    with pytest.raises(ToolError, match="relative"):
        inside(ws, str(tmp_path / "elsewhere"))


def test_edit_needs_exactly_one_match(tmp_path):
    (tmp_path / "f.txt").write_text("a b a")
    with pytest.raises(ToolError, match="2 times"):
        execute("edit_file", {"path": "f.txt", "old": "a", "new": "x"}, tmp_path)
    execute("edit_file", {"path": "f.txt", "old": "b", "new": "x"}, tmp_path)
    assert (tmp_path / "f.txt").read_text() == "a x a"


def test_write_then_read_and_list(tmp_path):
    execute("write_file", {"path": "notes/todo.md", "content": "buy milk"}, tmp_path)
    assert execute("read_file", {"path": "notes/todo.md"}, tmp_path) == "buy milk"
    assert "todo.md" in execute("list_files", {"path": "notes"}, tmp_path)


def test_search_finds_matching_lines(tmp_path):
    (tmp_path / "a.py").write_text("def hello():\n    pass\n")
    out = execute("search_text", {"pattern": "def \\w+"}, tmp_path)
    assert "a.py:1: def hello():" in out


def test_command_runs_in_the_workspace(tmp_path):
    out = execute("run_command", {"command": "pwd && echo hi"}, tmp_path)
    assert str(tmp_path.resolve()) in out and "hi" in out and "exit code 0" in out


def test_reads_never_ask_but_writes_do(tmp_path):
    asked = []
    server = ScriptedServer([call("list_files", path="."), text("nothing here")])
    run_agent_turn(server, [], tmp_path, lambda k, d: asked.append(k) or "once", lambda m: None, Permissions())
    assert asked == []


def test_approved_write_happens_and_the_model_sees_the_result(tmp_path):
    messages = [{"role": "user", "content": "make hello.txt"}]
    server = ScriptedServer([call("write_file", path="hello.txt", content="hi"), text("Created hello.txt.")])
    lines = []
    final = run_agent_turn(server, messages, tmp_path, lambda k, d: "once", lines.append, Permissions())
    assert (tmp_path / "hello.txt").read_text() == "hi"
    assert final == "Created hello.txt."
    assert any(m["role"] == "tool" and "wrote hello.txt" in m["content"] for m in messages)
    assert lines == ["Done: write hello.txt (2 characters)"]


def test_refused_action_does_not_happen(tmp_path):
    messages = []
    server = ScriptedServer([call("run_command", command="touch proof.txt"), text("Okay, skipped.")])
    lines = []
    run_agent_turn(server, messages, tmp_path, lambda k, d: "deny", lines.append, Permissions())
    assert not (tmp_path / "proof.txt").exists()
    assert any("refused" in m["content"].lower() for m in messages if m["role"] == "tool")
    assert lines[0].startswith("Refused: run:")


def test_session_permission_asks_only_once_per_kind(tmp_path):
    asked = []

    def ask(kind, desc):
        asked.append(kind)
        return "session"

    server = ScriptedServer([call("write_file", path="a.txt", content="1"),
                             call("write_file", path="b.txt", content="2"), text("done")])
    run_agent_turn(server, [], tmp_path, ask, lambda m: None, Permissions())
    assert asked == ["write"]
    assert (tmp_path / "b.txt").exists()


def test_a_failed_tool_is_reported_back_not_raised(tmp_path):
    messages = []
    server = ScriptedServer([call("read_file", path="missing.txt"), text("It is not there.")])
    lines = []
    run_agent_turn(server, messages, tmp_path, lambda k, d: "once", lines.append, Permissions())
    assert any(m["role"] == "tool" and m["content"].startswith("error:") for m in messages)
    assert lines[0].startswith("Failed:")


def test_step_limit_stops_a_runaway_loop(tmp_path):
    server = ScriptedServer([call("list_files", path=".")] * 3)
    lines = []
    final = run_agent_turn(server, [], tmp_path, lambda k, d: "once", lines.append, Permissions(), max_steps=2)
    assert "step limit" in final
    assert lines[-1].startswith("Stopped after 2 steps")
