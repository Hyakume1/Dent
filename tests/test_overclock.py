import asyncio
import json

from dent import settings as settings_mod
from dent.app import ChatScreen, DentApp


class Scripted:
    def __init__(self, name, replies):
        self.name = name
        self.replies = list(replies)
        self.seen = []

    def complete(self, messages, tools=None):
        self.seen.append([m.get("content") for m in messages])
        return self.replies.pop(0)

    def stop(self):
        pass


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def text(t):
    return {"role": "assistant", "content": t}


def test_overclock_plans_with_the_higher_model_then_the_base_model_implements(tmp_path, monkeypatch):
    settings_path = tmp_path / "settings.json"
    settings_mod.save(settings_mod.Settings(model_dir=str(tmp_path / "models"),
                                            base_model="path:/x/fast.gguf", higher_model="path:/x/strong.gguf"),
                      settings_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    higher = Scripted("higher", [call("write_file", path="out.txt", content="blocked"),
                                 text("1. Create out.txt with the answer.")])
    base = Scripted("base", [call("write_file", path="out.txt", content="done"), text("Created out.txt.")])
    loads = []

    def fake_load(self, which):
        loads.append(which)
        self.app.chat_server = higher if which == "higher" else base
        self.app.call_from_thread(self._use_model, which)

    monkeypatch.setattr(ChatScreen, "_load_blocking", fake_load)

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            app.chat_server = base
            scr.query_one("#agent-on").value = True
            scr.query_one("#workspace").value = str(ws)
            monkeypatch.setattr(scr, "_ask", lambda kind, desc: "once")
            scr.cmd_overclock("write out.txt with the answer")
            for _ in range(300):
                await pilot.pause(0.1)
                if not scr.busy:
                    break
            assert loads == ["higher", "base"]
            assert scr.which == "base"
            assert not any("blocked" in m["content"] for m in scr.history if m["role"] == "tool")
            assert any("Plan mode is on" in (m["content"] or "") for m in scr.history if m["role"] == "tool")
            assert (ws / "out.txt").read_text() == "done"

    asyncio.run(run())


def test_overclock_needs_agent_mode_and_a_task(tmp_path):
    settings_path = tmp_path / "settings.json"
    settings_mod.save(settings_mod.Settings(model_dir=str(tmp_path / "models"),
                                            higher_model="path:/x/strong.gguf"), settings_path)

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            scr.cmd_overclock("")
            assert "Use /overclock <task>" in str(scr.query(".note").last().render())
            scr.cmd_overclock("fix it")
            assert "Tick Agent first" in str(scr.query(".note").last().render())
            assert scr.busy is False

    asyncio.run(run())
