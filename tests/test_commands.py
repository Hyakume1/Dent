import asyncio
import json

from dent import settings as settings_mod
from dent.agent import Permissions
from dent.app import ChatScreen, DentApp, CommandsScreen


class FakeServer:
    def __init__(self, summary="A short summary."):
        self.summary = summary
        self.calls = []

    def stop(self):
        pass

    def complete(self, messages, tools=None):
        self.calls.append(messages)
        return {"role": "assistant", "content": self.summary}


def run_app(tmp_path, scenario):
    settings_path = tmp_path / "settings.json"
    settings_mod.save(settings_mod.Settings(model_dir=str(tmp_path / "models")), settings_path)

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            await scenario(app, app.screen, pilot)

    asyncio.run(run())


def notes(scr):
    return [str(w.render()) for w in scr.query(".note")]


def test_unknown_command_points_to_help(tmp_path):
    async def scenario(app, scr, pilot):
        scr.run_typed_command("/nope")
        await pilot.pause(0.2)
        assert "Unknown command /nope" in notes(scr)[-1]
    run_app(tmp_path, scenario)


def test_help_opens_the_guide(tmp_path):
    async def scenario(app, scr, pilot):
        scr.run_typed_command("/help")
        await pilot.pause(0.5)
        assert isinstance(app.screen, CommandsScreen)
    run_app(tmp_path, scenario)


def test_plan_mode_toggles_and_blocks_changes(tmp_path):
    async def scenario(app, scr, pilot):
        scr.run_typed_command("/plan on")
        await pilot.pause(0.2)
        assert scr.permissions.plan_mode is True
        scr.run_typed_command("/plan")
        await pilot.pause(0.2)
        assert scr.permissions.plan_mode is False
    run_app(tmp_path, scenario)


def test_undo_restores_an_edited_file(tmp_path):
    from dent.agent import execute, undo_last
    perms = Permissions()
    f = tmp_path / "a.txt"
    f.write_text("before")
    target = f.resolve()
    perms.changes.append((target, "before"))
    execute("write_file", {"path": "a.txt", "content": "after"}, tmp_path)
    assert f.read_text() == "after"
    assert undo_last(perms).startswith("Undid")
    assert f.read_text() == "before"
    assert undo_last(perms) == "Nothing to undo."


def test_undo_removes_a_file_the_agent_created(tmp_path):
    from dent.agent import undo_last
    perms = Permissions()
    f = tmp_path / "new.txt"
    f.write_text("x")
    perms.changes.append((f.resolve(), None))
    undo_last(perms)
    assert not f.exists()


def test_export_writes_the_conversation(tmp_path):
    out = tmp_path / "chat.md"

    async def scenario(app, scr, pilot):
        scr.history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        scr.run_typed_command(f"/export {out}")
        await pilot.pause(0.2)
        text = out.read_text()
        assert "## You" in text and "hi" in text and "## Model" in text and "hello" in text
    run_app(tmp_path, scenario)


def test_clear_empties_the_conversation(tmp_path):
    async def scenario(app, scr, pilot):
        scr.history = [{"role": "user", "content": "hi"}]
        scr.run_typed_command("/clear")
        await pilot.pause(0.2)
        assert scr.history == []
    run_app(tmp_path, scenario)


def test_add_dir_and_permissions_reset(tmp_path):
    extra = tmp_path / "other"
    extra.mkdir()

    async def scenario(app, scr, pilot):
        scr.run_typed_command(f"/add-dir {extra}")
        await pilot.pause(0.2)
        assert extra.resolve() in scr.extra_dirs
        scr.permissions.allowed_for_session.add("write")
        scr.run_typed_command("/permissions reset")
        await pilot.pause(0.2)
        assert scr.permissions.allowed_for_session == set()
    run_app(tmp_path, scenario)


def test_compact_replaces_history_with_a_summary(tmp_path):
    async def scenario(app, scr, pilot):
        app.chat_server = FakeServer("Ada is the user. She asked about files.")
        scr.history = [{"role": "user", "content": "My name is Ada."},
                       {"role": "assistant", "content": "Nice to meet you, Ada."}]
        scr.run_typed_command("/compact")
        for _ in range(100):
            await pilot.pause(0.1)
            if not scr.busy:
                break
        assert len(scr.history) == 2
        assert "Ada is the user" in scr.history[0]["content"]
    run_app(tmp_path, scenario)


def test_status_reports_the_model_and_conversation(tmp_path):
    async def scenario(app, scr, pilot):
        scr.history = [{"role": "user", "content": "x" * 400}]
        scr.run_typed_command("/status")
        await pilot.pause(0.2)
        text = notes(scr)[-1]
        assert "Model:" in text and "Conversation: 1 messages" in text and "Plan mode: off" in text
    run_app(tmp_path, scenario)


def test_commands_are_refused_while_a_reply_runs(tmp_path):
    async def scenario(app, scr, pilot):
        scr.history = [{"role": "user", "content": "keep me"}]
        scr.busy = True
        scr.run_typed_command("/clear")
        await pilot.pause(0.2)
        assert "Wait for the reply" in notes(scr)[-1]
        assert scr.history == [{"role": "user", "content": "keep me"}]
        scr.busy = False
    run_app(tmp_path, scenario)
