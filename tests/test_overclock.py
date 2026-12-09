import asyncio
import json

from dent import settings as settings_mod
from dent.app import ChatScreen, DentApp


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def complete(self, messages, tools=None):
        self.requests.append(messages[-1].get("content"))
        return self.replies.pop(0)

    def stop(self):
        pass


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def text(t):
    return {"role": "assistant", "content": t}


def setup(tmp_path, monkeypatch, higher_replies, base_replies=()):
    settings_path = tmp_path / "settings.json"
    settings_mod.save(settings_mod.Settings(model_dir=str(tmp_path / "models"),
                                            base_model="path:/x/fast.gguf", higher_model="path:/x/strong.gguf"),
                      settings_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    models = {"higher": Scripted(higher_replies), "base": Scripted(list(base_replies) or [text("ok")])}
    loads = []

    def fake_load(self, which):
        loads.append(which)
        self.app.chat_server = models[which]
        self.app.call_from_thread(self._use_model, which)

    monkeypatch.setattr(ChatScreen, "_load_blocking", fake_load)
    return settings_path, ws, loads, models


async def run_overclock(tmp_path, monkeypatch, choices, higher, base=(), task="write out.txt"):
    settings_path, ws, loads, models = setup(tmp_path, monkeypatch, higher, base)
    answers = list(choices)

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            app.chat_server = models["base"]
            scr.which = "base"
            scr.query_one("#agent-on").value = True
            scr.query_one("#workspace").value = str(ws)
            monkeypatch.setattr(scr, "_ask", lambda kind, desc: "once")
            monkeypatch.setattr(scr, "_ask_plan", lambda plan, fast: answers.pop(0))
            scr.cmd_overclock(task)
            for _ in range(300):
                await pilot.pause(0.1)
                if not scr.busy:
                    break
            await pilot.pause(0.3)
            return scr

    scr = asyncio.run(run())
    return scr, ws, loads, models


def test_implement_has_the_base_model_carry_out_the_approved_plan(tmp_path, monkeypatch):
    scr, ws, loads, models = asyncio.run(_implement(tmp_path, monkeypatch)) if False else (None, None, None, None)
    scr, ws, loads, models = _run(tmp_path, monkeypatch, [("implement", "")],
                                  [call("write_file", path="out.txt", content="blocked"), text("1. write out.txt")],
                                  [call("write_file", path="out.txt", content="done"), text("Created it.")])
    assert loads == ["higher", "base"]
    assert scr.which == "base"
    assert (ws / "out.txt").read_text() == "done"
    assert any("Plan mode is on" in (m["content"] or "") for m in scr.history if m["role"] == "tool")


def test_keep_has_the_higher_model_implement_it(tmp_path, monkeypatch):
    scr, ws, loads, models = _run(tmp_path, monkeypatch, [("keep", "")],
                                  [text("1. write out.txt"), call("write_file", path="out.txt", content="kept"),
                                   text("Done.")])
    assert loads == ["higher"]
    assert scr.which == "higher"
    assert (ws / "out.txt").read_text() == "kept"


def test_revise_asks_the_higher_model_for_a_new_plan(tmp_path, monkeypatch):
    scr, ws, loads, models = _run(tmp_path, monkeypatch, [("revise", "use lowercase"), ("implement", "")],
                                  [text("1. write OUT.txt"), text("1. write out.txt in lowercase")],
                                  [call("write_file", path="out.txt", content="x"), text("ok")])
    assert len(models["higher"].requests) == 2
    assert "lowercase" in models["higher"].requests[1]
    assert (ws / "out.txt").exists()


def test_stop_after_the_plan_changes_nothing_and_stays_on_the_higher_model(tmp_path, monkeypatch):
    scr, ws, loads, models = _run(tmp_path, monkeypatch, [("stop", "")], [text("1. write out.txt")])
    assert loads == ["higher"]
    assert scr.which == "higher"
    assert not (ws / "out.txt").exists()


def test_overclock_button_takes_the_task_from_the_message_box(tmp_path, monkeypatch):
    settings_path, ws, loads, models = setup(tmp_path, monkeypatch, [text("1. nothing")], [text("ok")])

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            app.chat_server = models["base"]
            scr.query_one("#agent-on").value = True
            scr.query_one("#workspace").value = str(ws)
            monkeypatch.setattr(scr, "_ask_plan", lambda plan, fast: ("stop", ""))
            scr.query_one("#prompt").value = "check the folder"
            scr.query_one("#overclock").press()
            for _ in range(300):
                await pilot.pause(0.1)
                if not scr.busy:
                    break
            assert loads == ["higher"]
            assert scr.query_one("#prompt").value == ""

    asyncio.run(run())


def test_overclock_needs_agent_mode_and_a_task(tmp_path, monkeypatch):
    settings_path, ws, loads, models = setup(tmp_path, monkeypatch, [])

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            scr.cmd_overclock("")
            assert "Use /overclock <task>" in str(scr.query(".note").last().render())
            scr.cmd_overclock("fix it")
            assert "Tick Agent first" in str(scr.query(".note").last().render())
            assert scr.busy is False and loads == []

    asyncio.run(run())


def _run(tmp_path, monkeypatch, choices, higher, base=()):
    return asyncio.run(_run_async(tmp_path, monkeypatch, choices, higher, base))


async def _run_async(tmp_path, monkeypatch, choices, higher, base):
    settings_path, ws, loads, models = setup(tmp_path, monkeypatch, higher, base)
    answers = list(choices)
    result = {}

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            app.chat_server = models["base"]
            scr.which = "base"
            scr.query_one("#agent-on").value = True
            scr.query_one("#workspace").value = str(ws)
            monkeypatch.setattr(scr, "_ask", lambda kind, desc: "once")
            monkeypatch.setattr(scr, "_ask_plan", lambda plan, fast: answers.pop(0))
            scr.cmd_overclock("write out.txt")
            for _ in range(300):
                await pilot.pause(0.1)
                if not scr.busy:
                    break
            await pilot.pause(0.3)
            result["scr"] = scr

    await run()
    return result["scr"], ws, loads, models
