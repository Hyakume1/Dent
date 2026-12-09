import asyncio

from dent.app import ChatScreen, DentApp
from dent import settings as settings_mod


class FakeServer:
    def stop(self):
        pass


def test_redo_drops_the_last_reply_and_asks_again(tmp_path):
    settings_path = tmp_path / "settings.json"
    settings_mod.save(settings_mod.Settings(model_dir=str(tmp_path / "models")), settings_path)
    asked = []

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            assert isinstance(scr, ChatScreen)
            scr.history = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "old answer"}]
            scr.add_message("You", "first")
            scr.add_message("Model", "old answer")
            scr._submit = lambda text: asked.append(text)
            scr.app.chat_server = FakeServer()  # pretend a model is loaded
            scr.redo()
            await pilot.pause(0.2)
            assert asked == ["first"]
            assert scr.history == []
            assert [w for w in scr.query("#messages .you")] == []
            assert [w for w in scr.query("#messages .model")] == []

    asyncio.run(run())


def test_redo_with_nothing_to_redo_says_so(tmp_path):
    settings_path = tmp_path / "settings.json"
    settings_mod.save(settings_mod.Settings(model_dir=str(tmp_path / "models")), settings_path)

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            app.chat_server = FakeServer()
            scr.redo()
            await pilot.pause(0.2)
            assert "Nothing to redo" in str(scr.query_one("#chat-status").render())

    asyncio.run(run())
