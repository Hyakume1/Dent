import asyncio
import json

from dent import settings as settings_mod
from dent.app import ChatScreen, DentApp


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)

    def complete(self, messages, tools=None):
        return self.replies.pop(0)

    def stop(self):
        pass


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def text(t):
    return {"role": "assistant", "content": t}


def setup(tmp_path, monkeypatch, higher_replies):
    settings_path = tmp_path / "settings.json"
    settings_mod.save(settings_mod.Settings(model_dir=str(tmp_path / "models"),
                                            base_model="path:/x/fast.gguf", higher_model="path:/x/strong.gguf"),
                      settings_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    higher = Scripted(higher_replies)
    base = Scripted([text("back")])
    loads = []

    def fake_load(self, which):
        loads.append(which)
        self.app.chat_server = higher if which == "higher" else base
        self.app.call_from_thread(self._use_model, which)

    monkeypatch.setattr(ChatScreen, "_load_blocking", fake_load)
    return settings_path, ws, loads


async def wait_idle(pilot, scr):
    for _ in range(300):
        await pilot.pause(0.1)
        if not scr.busy:
            return


def test_overclock_runs_the_task_on_the_higher_model_then_loads_the_previous_one(tmp_path, monkeypatch):
    settings_path, ws, loads = setup(tmp_path, monkeypatch, [
        call("write_file", path="out.txt", content="done"), text("Created out.txt.")])

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            app.chat_server = Scripted([])
            scr.query_one("#agent-on").value = True
            scr.query_one("#workspace").value = str(ws)
            monkeypatch.setattr(scr, "_ask", lambda kind, desc: "once")
            scr.cmd_overclock("write out.txt with the answer")
            await wait_idle(pilot, scr)
            assert loads == ["higher", "base"]          # strongest first, previous model back after
            assert scr.which == "base"
            assert (ws / "out.txt").read_text() == "done"

    asyncio.run(run())


def test_overclock_button_takes_the_task_from_the_message_box(tmp_path, monkeypatch):
    settings_path, ws, loads = setup(tmp_path, monkeypatch, [text("Nothing to change.")])

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            app.chat_server = Scripted([])
            scr.query_one("#agent-on").value = True
            scr.query_one("#workspace").value = str(ws)
            scr.query_one("#prompt").value = "check the folder"
            scr.query_one("#overclock").press()
            await wait_idle(pilot, scr)
            assert loads == ["higher", "base"]
            assert scr.query_one("#prompt").value == ""

    asyncio.run(run())


def test_overclock_needs_agent_mode_and_a_task(tmp_path, monkeypatch):
    settings_path, ws, loads = setup(tmp_path, monkeypatch, [])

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
