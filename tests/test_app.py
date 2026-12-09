import asyncio

from dent import settings as settings_mod
from dent.app import DentApp


def test_app_starts_and_reaches_every_screen(tmp_path):
    path = tmp_path / "settings.json"

    async def run():
        app = DentApp(settings_path=path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            # Home screen is up with the menu.
            assert app.screen.query_one("#menu") is not None

            # Hardware screen opens and closes.
            await pilot.press("down", "down", "enter")
            await pilot.pause()
            assert type(app.screen).__name__ == "HardwareScreen"
            await pilot.press("escape")
            await pilot.pause()

            # Configurations screen lists the recommended profile first.
            await pilot.press("up", "up", "enter")
            await pilot.pause()
            assert type(app.screen).__name__ == "ConfigurationsScreen"
            await pilot.press("escape")
            await pilot.pause()

            # Custom build screen opens.
            await pilot.press("down", "enter")
            await pilot.pause()
            assert type(app.screen).__name__ == "CustomScreen"

    asyncio.run(run())


def test_choosing_a_configuration_saves_it(tmp_path):
    path = tmp_path / "settings.json"

    async def run():
        app = DentApp(settings_path=path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("enter")  # Configurations
            await pilot.pause()
            await pilot.press("enter")  # first row: Recommended
            await pilot.pause()
            assert type(app.screen).__name__ == "DownloadScreen"

    asyncio.run(run())
    saved = settings_mod.load(path)
    assert saved.profile == "recommended"
    assert saved.base_model and saved.higher_model
