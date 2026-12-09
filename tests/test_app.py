import asyncio

async def goto(app, pilot, item_id):
    """Open a main-menu item by its id, so the tests do not depend on the item order."""
    from textual.widgets import ListView
    menu = app.screen.query_one("#menu", ListView)
    menu.index = [c.id for c in menu.children].index(item_id)
    await pilot.press("enter")
    await pilot.pause()


from dent import settings as settings_mod
from dent.app import DentApp
from dent.refs import catalog_ref


def _saved_settings(path, name="Everyday"):
    s = settings_mod.Settings(model_dir=str(path.parent / "models"))
    s.saved_configs = [{
        "name": name,
        "base": catalog_ref("qwen35-2b-q4"),
        "higher": None,
        "image": None,
    }]
    settings_mod.save(s, path)


def test_app_starts_and_reaches_every_screen(tmp_path):
    path = tmp_path / "settings.json"

    async def run():
        app = DentApp(settings_path=path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert app.screen.query_one("#menu") is not None

            await goto(app, pilot, "go-hardware")
            await pilot.pause()
            assert type(app.screen).__name__ == "HardwareScreen"
            await pilot.press("escape")
            await pilot.pause()

            await goto(app, pilot, "go-configs")
            await pilot.pause()
            assert type(app.screen).__name__ == "ConfigurationsScreen"
            await pilot.press("escape")
            await pilot.pause()

            await goto(app, pilot, "go-custom")
            await pilot.pause()
            assert type(app.screen).__name__ == "CustomScreen"

    asyncio.run(run())


def test_configurations_lists_only_saved_entries(tmp_path):
    path = tmp_path / "settings.json"
    _saved_settings(path)

    async def run():
        app = DentApp(settings_path=path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await goto(app, pilot, "go-configs")
            await pilot.pause()
            table = app.screen.query_one("#configs")
            assert table.row_count == 1  # no recommended or preset rows
            await pilot.press("enter")  # open the saved one
            await pilot.pause()
            assert type(app.screen).__name__ == "DownloadScreen"

    asyncio.run(run())
    saved = settings_mod.load(path)
    assert saved.profile == "Everyday"
    assert saved.base_model == catalog_ref("qwen35-2b-q4")


def test_empty_configurations_shows_guidance(tmp_path):
    path = tmp_path / "settings.json"

    async def run():
        app = DentApp(settings_path=path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await goto(app, pilot, "go-configs")
            await pilot.pause()
            hint = str(app.screen.query_one("#hint").render())
            assert "no saved configurations" in hint.lower()
            assert app.screen.query_one("#configs").display is False

    asyncio.run(run())


def test_custom_build_saves_a_named_configuration(tmp_path):
    path = tmp_path / "settings.json"

    async def run():
        app = DentApp(settings_path=path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await goto(app, pilot, "go-custom")
            await pilot.pause()
            app.screen.query_one("#name").value = "Mine"
            await pilot.pause()
            notes = tmp_path / "notes.txt"
            notes.write_text("not a model")
            app.screen.query_one("#base-path").value = str(notes)  # real file, wrong type: must be refused
            await pilot.pause()
            app.screen.query_one("#save").press()
            await pilot.pause()
            assert "not a .gguf" in str(app.screen.query_one("#error").render())
            assert type(app.screen).__name__ == "CustomScreen"

            app.screen.query_one("#base-path").value = ""
            await pilot.pause()
            app.screen.query_one("#save").press()
            await pilot.pause()
            assert type(app.screen).__name__ == "DownloadScreen"

    asyncio.run(run())
    saved = settings_mod.load(path)
    names = [c["name"] for c in saved.saved_configs]
    assert names == ["Mine"]
    assert saved.saved_configs[0]["base"].startswith("catalog:")


def test_choose_for_me_fills_the_slots_for_this_computer(tmp_path):
    path = tmp_path / "settings.json"

    async def run():
        app = DentApp(settings_path=path)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await goto(app, pilot, "go-custom")
            await pilot.pause()
            app.screen.query_one("#choose").press()
            await pilot.pause()
            advice = str(app.screen.query_one("#advice").render())
            assert "Base:" in advice or "No model" in advice or "Not even" in advice
            assert app.screen.query_one("#name").value

    asyncio.run(run())
