import asyncio

from dent.app import ChatScreen, CommandsScreen, DentApp
from dent.help import SECTIONS, as_text
from dent import settings as settings_mod


def test_guide_covers_each_section_and_the_main_buttons():
    titles = [t for t, _ in SECTIONS]
    assert "Chat buttons" in titles and "Agent" in titles and "Starting Dent" in titles
    text = as_text()
    for name in ("Stop", "New chat", "Commands", "Allow once", "dent chat", "dent --check"):
        assert name in text


def test_commands_button_opens_and_closes_the_guide(tmp_path):
    settings_path = tmp_path / "settings.json"
    settings_mod.save(settings_mod.Settings(model_dir=str(tmp_path / "models")), settings_path)

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            assert isinstance(app.screen, ChatScreen)
            app.screen.query_one("#commands").press()
            await pilot.pause(0.5)
            assert isinstance(app.screen, CommandsScreen)
            text = str(app.screen.query_one("#commands-text").render())
            assert "Agent" in text
            await pilot.press("escape")
            await pilot.pause(0.5)
            assert isinstance(app.screen, ChatScreen)

    asyncio.run(run())


def test_every_typed_command_is_in_the_guide():
    from dent.app import TYPED_COMMANDS
    from dent.help import SECTIONS
    listed = " ".join(name for _, items in SECTIONS for name, _ in items)
    for name in TYPED_COMMANDS:
        assert f"/{name}" in listed, name
