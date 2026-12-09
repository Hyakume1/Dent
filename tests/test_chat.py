import asyncio
import stat

from dent.app import ChatScreen, DentApp
from dent.catalog import chat_model
from dent.chat import chat_file, find_llama_server
from dent.refs import catalog_ref, path_ref
from dent import settings as settings_mod


def test_find_llama_server_uses_configured_path_then_build_folders(tmp_path):
    binary = tmp_path / "llama.cpp" / "build" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("x")
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    assert find_llama_server(str(binary), home=tmp_path) == binary
    assert find_llama_server(None, home=tmp_path) == binary


def test_find_llama_server_returns_none_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert find_llama_server(None, home=tmp_path) is None


def test_chat_file_points_catalog_models_at_the_download_folder(tmp_path):
    key = "qwen35-0.8b-q4"
    expected = tmp_path / "chat" / chat_model(key).file.filename
    assert chat_file(catalog_ref(key), tmp_path) == expected


def test_chat_file_uses_a_user_path_as_is(tmp_path):
    assert chat_file(path_ref(str(tmp_path / "mine.gguf")), tmp_path) == tmp_path / "mine.gguf"


def test_chat_without_a_downloaded_model_shows_setup_steps(tmp_path):
    settings_path = tmp_path / "settings.json"
    settings_mod.save(settings_mod.Settings(model_dir=str(tmp_path / "models"),
                                            base_model=catalog_ref("qwen35-0.8b-q4")), settings_path)

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert isinstance(app.screen, ChatScreen)
            assert app.screen.query_one("#prompt").disabled
            assert app.chat_server is None
            text = str(app.screen.query_one("#chat-status").render())
            assert "base model downloaded" in text

    asyncio.run(run())
