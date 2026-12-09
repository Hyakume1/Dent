import asyncio

from dent import conversations as convs
from dent import settings as settings_mod
from dent.app import ChatScreen, ConversationsScreen, ConfirmScreen, DentApp


def conv(cid, title, text="hello", updated="2026-12-09T10:00:00"):
    return {"id": cid, "title": title, "created": updated, "which": "base", "ref": None,
            "history": [{"role": "user", "content": text}, {"role": "assistant", "content": "hi back"}],
            "workspace": ".", "extra_dirs": [], "agent": False, "updated": updated}


def test_save_list_load_delete_roundtrip(tmp_path):
    convs.save(conv("a1", "First", updated="2026-12-01T09:00:00"), tmp_path)
    convs.save(conv("b2", "Second", updated="2026-12-05T09:00:00"), tmp_path)
    listed = convs.list_all(tmp_path)
    assert [c["id"] for c in listed] == ["b2", "a1"]  # newest first
    assert convs.load("a1", tmp_path)["title"] == "First"
    assert convs.delete("a1", tmp_path) is True
    assert convs.load("a1", tmp_path) is None
    assert [c["id"] for c in convs.list_all(tmp_path)] == ["b2"]


def test_damaged_files_are_skipped(tmp_path):
    convs.save(conv("ok1", "Fine"), tmp_path)
    (convs.chats_dir(tmp_path) / "broken.json").write_text("{not json")
    assert [c["id"] for c in convs.list_all(tmp_path)] == ["ok1"]


def test_title_is_short_and_one_line():
    assert convs.title_from("a  very\nlong   message") == "a very long message"
    assert convs.title_from("x" * 200).endswith("...")


def _app(tmp_path):
    settings_path = tmp_path / "settings.json"
    settings_mod.save(settings_mod.Settings(model_dir=str(tmp_path / "models")), settings_path)
    return settings_path


def test_chat_is_saved_and_can_be_reopened(tmp_path, monkeypatch):
    monkeypatch.setattr(convs, "chats_dir", lambda base=None: tmp_path / "chats")
    settings_path = _app(tmp_path)

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            scr.history = [{"role": "user", "content": "remember the word pear"},
                           {"role": "assistant", "content": "I will remember pear."}]
            scr._save_chat()
            saved = convs.list_all()
            assert len(saved) == 1 and saved[0]["title"] == "remember the word pear"
            scr._clear_view()
            scr._open_saved(saved[0]["id"])
            await pilot.pause(0.3)
            assert scr.history[0]["content"] == "remember the word pear"
            texts = [str(w.render()) for w in scr.query("#messages .msg")]
            assert any("remember the word pear" in t for t in texts)
            assert scr.chat_id == saved[0]["id"]

    asyncio.run(run())


def test_delete_from_the_list_asks_first(tmp_path, monkeypatch):
    monkeypatch.setattr(convs, "chats_dir", lambda base=None: tmp_path / "chats")
    convs.save(conv("gone1", "Delete me"), tmp_path / "chats" / "..")
    settings_path = _app(tmp_path)

    async def run():
        app = DentApp(settings_path=settings_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.3)
            app.push_screen(ConversationsScreen())
            await pilot.pause(0.3)
            screen = app.screen
            assert isinstance(screen, ConversationsScreen)
            screen.action_delete()
            await pilot.pause(0.3)
            assert isinstance(app.screen, ConfirmScreen)
            app.screen.dismiss(False)  # Cancel
            await pilot.pause(0.3)
            assert convs.load("gone1") is not None
            app.screen.action_delete()
            await pilot.pause(0.3)
            app.screen.dismiss(True)   # Delete
            await pilot.pause(0.3)
            assert convs.load("gone1") is None

    asyncio.run(run())


def test_new_chat_saves_the_old_one_first(tmp_path, monkeypatch):
    monkeypatch.setattr(convs, "chats_dir", lambda base=None: tmp_path / "chats")
    settings_path = _app(tmp_path)

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            scr.history = [{"role": "user", "content": "first topic"}, {"role": "assistant", "content": "ok"}]
            scr.new_chat()
            assert scr.history == [] and scr.chat_id is None
            assert [c["title"] for c in convs.list_all()] == ["first topic"]

    asyncio.run(run())
