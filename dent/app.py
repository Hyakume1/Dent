"""The Dent terminal app: a main menu, the configurations, and a download screen.

Flow: the main menu lists the configurations for this computer. Picking one
(or building a custom one) saves the choice and opens the download screen,
which fetches whatever is missing. Models are only ever downloaded after the
user presses Start.
"""

from __future__ import annotations

from pathlib import Path

from textual import on, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    ProgressBar,
    Select,
    Static,
)

from . import download, settings as settings_mod
from .catalog import CHAT_MODELS, IMAGE_MODELS, chat_model, image_model
from .hardware import Hardware, detect
from .profiles import PRESETS, Profile, all_profiles, fit_label, plan_downloads
from .recommend import chat_fit, image_fit
from .settings import Settings

CUSTOM = "custom"


def current_hardware(s: Settings) -> Hardware:
    return detect(s.model_path).with_override(s.gpu_vram_gib)


def active_profile(s: Settings) -> Profile | None:
    if not (s.base_model or s.higher_model or s.image_model):
        return None
    titles = {p.key: p.title for p in PRESETS}
    title = "Custom build" if s.profile == CUSTOM else titles.get(s.profile, "Recommended for this computer")
    return Profile(s.profile, title, s.base_model, s.higher_model, s.image_model, "")


class DentScreen(Screen):
    BINDINGS = [("escape", "app.pop_screen", "Back")]


class HomeScreen(DentScreen):
    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="home"):
            with Vertical(id="menu-col"):
                yield Label("Main menu", classes="title")
                yield ListView(
                    ListItem(Label("Configurations"), id="go-configs"),
                    ListItem(Label("Custom build"), id="go-custom"),
                    ListItem(Label("Hardware and settings"), id="go-hardware"),
                    ListItem(Label("Downloads"), id="go-downloads"),
                    ListItem(Label("Quit"), id="go-quit"),
                    id="menu",
                )
            with Vertical(id="status-col"):
                yield Label("This computer", classes="title")
                yield Static(id="hw-summary")
                yield Label("Active configuration", classes="title")
                yield Static(id="active-summary")
        yield Footer()

    def on_mount(self) -> None:
        self.refresh_status()

    def on_screen_resume(self) -> None:
        self.refresh_status()

    def refresh_status(self) -> None:
        s = self.app.settings
        hw = current_hardware(s)
        self.query_one("#hw-summary", Static).update("\n".join(hw.summary_lines()))
        profile = active_profile(s)
        if profile is None:
            text = "None yet. Pick a configuration to get started."
        else:
            parts = []
            for role, key in (("Base", profile.base), ("Higher", profile.higher), ("Image", profile.image)):
                if key:
                    name = (
                        next(m.name for m in CHAT_MODELS if m.key == key)
                        if role != "Image"
                        else next(m.name for m in IMAGE_MODELS if m.key == key)
                    )
                    parts.append(f"{role:<7} {name}")
                else:
                    parts.append(f"{role:<7} none")
            text = f"{profile.title}\n" + "\n".join(parts)
        self.query_one("#active-summary", Static).update(text)

    @on(ListView.Selected, "#menu")
    def menu_chosen(self, event: ListView.Selected) -> None:
        target = event.item.id
        if target == "go-configs":
            self.app.push_screen(ConfigurationsScreen())
        elif target == "go-custom":
            self.app.push_screen(CustomScreen())
        elif target == "go-hardware":
            self.app.push_screen(HardwareScreen())
        elif target == "go-downloads":
            self.app.push_screen(DownloadScreen())
        elif target == "go-quit":
            self.app.exit()


class ConfigurationsScreen(DentScreen):
    BINDINGS = [("escape", "app.pop_screen", "Back")]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Label("Pick a configuration. Enter selects it and opens the download screen.", classes="hint")
        yield DataTable(id="configs", cursor_type="row")
        yield Static(id="blurb", classes="hint")
        yield Footer()

    def on_mount(self) -> None:
        s = self.app.settings
        hw = current_hardware(s)
        table = self.query_one(DataTable)
        table.add_columns("Configuration", "Base", "Higher", "Image", "How it runs here")
        self.profiles = {p.key: p for p in all_profiles(hw)}
        for p in self.profiles.values():
            table.add_row(
                p.title,
                _chat_name(p.base),
                _chat_name(p.higher),
                _image_name(p.image),
                fit_label(p, hw),
                key=p.key,
            )
        table.focus()
        self._show_blurb(next(iter(self.profiles)))

    def _show_blurb(self, key: str) -> None:
        self.query_one("#blurb", Static).update(self.profiles[key].blurb)

    @on(DataTable.RowHighlighted, "#configs")
    def highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._show_blurb(str(event.row_key.value))

    @on(DataTable.RowSelected, "#configs")
    def chosen(self, event: DataTable.RowSelected) -> None:
        profile = self.profiles[str(event.row_key.value)]
        s = self.app.settings
        s.profile = profile.key
        s.base_model, s.higher_model, s.image_model = profile.base, profile.higher, profile.image
        self.app.save_settings()
        self.app.push_screen(DownloadScreen())


class CustomScreen(DentScreen):
    def compose(self) -> ComposeResult:
        yield Header()
        s = self.app.settings
        hw = current_hardware(s)
        base_opts = [(f"{m.name}  ({m.size_bytes / 2**30:.1f} GiB)", m.key) for m in CHAT_MODELS if m.tier == "base"]
        higher_opts = [(f"{m.name}  ({m.size_bytes / 2**30:.1f} GiB)", m.key) for m in CHAT_MODELS if m.tier == "higher"]
        image_opts = [(f"{m.name}  ({m.size_bytes / 2**30:.1f} GiB)", m.key) for m in IMAGE_MODELS]
        image_opts.append(("No image model", "none"))
        yield Label(
            "Pick one base model, one higher model and one image model. "
            "Models that will not run on this computer are marked.",
            classes="hint",
        )
        yield Label("Base chat model")
        yield Select(_mark(base_opts, hw), value=s.base_model or Select.BLANK, allow_blank=True, id="base", prompt="Choose a base model")
        yield Label("Higher chat model")
        yield Select(_mark(higher_opts, hw), value=s.higher_model or Select.BLANK, allow_blank=True, id="higher", prompt="Choose a higher model")
        yield Label("Image model")
        yield Select(_mark(image_opts, hw), value=s.image_model or "none", allow_blank=False, id="image")
        with Horizontal(classes="buttons"):
            yield Button("Save and download", variant="primary", id="save")
            yield Button("Back", id="back")
        yield Footer()

    @on(Button.Pressed, "#save")
    def save(self) -> None:
        s = self.app.settings
        base = self.query_one("#base", Select).value
        higher = self.query_one("#higher", Select).value
        image = self.query_one("#image", Select).value
        s.profile = CUSTOM
        s.base_model = base if isinstance(base, str) else None
        s.higher_model = higher if isinstance(higher, str) else None
        s.image_model = image if isinstance(image, str) and image != "none" else None
        self.app.save_settings()
        self.app.push_screen(DownloadScreen())

    @on(Button.Pressed, "#back")
    def back(self) -> None:
        self.app.pop_screen()


class HardwareScreen(DentScreen):
    def compose(self) -> ComposeResult:
        yield Header()
        s = self.app.settings
        hw = current_hardware(s)
        yield Static("\n".join(hw.summary_lines()), id="hw-details")
        yield Label(
            "If the GPU memory is wrong or not detected, type it here in GiB (leave empty to use detection).",
            classes="hint",
        )
        yield Input(
            value="" if s.gpu_vram_gib is None else f"{s.gpu_vram_gib:g}",
            placeholder="e.g. 16",
            id="vram",
        )
        yield Label("Where models are stored")
        yield Input(value=s.model_dir, id="model-dir")
        yield Label("", id="error", classes="error")
        with Horizontal(classes="buttons"):
            yield Button("Save", variant="primary", id="save")
            yield Button("Back", id="back")
        yield Footer()

    @on(Button.Pressed, "#save")
    def save(self) -> None:
        s = self.app.settings
        raw = self.query_one("#vram", Input).value.strip()
        error = self.query_one("#error", Label)
        if raw:
            try:
                value = float(raw)
                if not 0 < value < 1024:
                    raise ValueError
            except ValueError:
                error.update("GPU memory must be a number of GiB between 0 and 1024.")
                return
            s.gpu_vram_gib = value
        else:
            s.gpu_vram_gib = None
        model_dir = self.query_one("#model-dir", Input).value.strip()
        if not model_dir:
            error.update("Model folder cannot be empty.")
            return
        s.model_dir = model_dir
        self.app.save_settings()
        self.app.pop_screen()

    @on(Button.Pressed, "#back")
    def back(self) -> None:
        self.app.pop_screen()


class DownloadScreen(DentScreen):
    def compose(self) -> ComposeResult:
        yield Header()
        yield Label("", id="plan-title", classes="title")
        yield DataTable(id="plan", cursor_type="none")
        yield ProgressBar(id="bar", total=100, show_eta=False)
        yield Label("", id="status")
        with Horizontal(classes="buttons"):
            yield Button("Start download", variant="primary", id="start")
            yield Button("Back", id="back")
        yield Footer()

    def on_mount(self) -> None:
        s = self.app.settings
        profile = active_profile(s)
        self.planned: list = []
        self._cancel = False
        table = self.query_one("#plan", DataTable)
        table.add_columns("File", "Size", "Status")
        if profile is None:
            self.query_one("#plan-title", Label).update("Nothing selected yet.")
            self.query_one("#start", Button).disabled = True
            return
        self.query_one("#plan-title", Label).update(f"Configuration: {profile.title}")
        self.planned = plan_downloads(s, profile)
        for p in self.planned:
            table.add_row(p.label, f"{p.file.size_bytes / 2**30:.2f} GiB", "ready" if p.present else "to download")
        missing = [p for p in self.planned if not p.present]
        if not missing:
            self.query_one("#status", Label).update("Everything is already downloaded.")
            self.query_one("#start", Button).disabled = True
        else:
            total = sum(p.file.size_bytes for p in missing)
            self.query_one("#status", Label).update(
                f"{len(missing)} file(s) to download, {total / 2**30:.1f} GiB in total. "
                f"Saved in {self.app.settings.model_path}"
            )

    @on(Button.Pressed, "#start")
    def start(self) -> None:
        self.query_one("#start", Button).disabled = True
        self._cancel = False
        self.run_download()

    @on(Button.Pressed, "#back")
    def back(self) -> None:
        self._cancel = True
        self.app.pop_screen()

    @work(thread=True, exclusive=True)
    def run_download(self) -> None:
        s = self.app.settings
        missing = [p for p in self.planned if not p.present]
        total = sum(p.file.size_bytes for p in missing) or 1
        finished = 0

        for index, item in enumerate(missing, start=1):
            base_done = finished

            def progress(done: int, size: int, label=item.label, base_done=base_done) -> None:
                overall = (base_done + done) / total * 100
                self.app.call_from_thread(self._set_progress, overall, f"{index}/{len(missing)} {label}: {done / 2**20:.0f} of {size / 2**20:.0f} MiB")

            try:
                download.fetch(item.file, item.dest, progress, lambda: self._cancel)
            except Exception as e:  # network or disk errors: report and stop, the .part file is kept for resume
                self.app.call_from_thread(self._set_status, f"Stopped: {e}")
                self.app.call_from_thread(self._enable_start)
                return
            finished += item.file.size_bytes

        self.app.call_from_thread(self._set_progress, 100.0, "All files downloaded.")
        self.app.call_from_thread(self._mark_done)

    def _set_progress(self, percent: float, text: str) -> None:
        self.query_one("#bar", ProgressBar).update(progress=percent)
        self.query_one("#status", Label).update(text)

    def _set_status(self, text: str) -> None:
        self.query_one("#status", Label).update(text)

    def _enable_start(self) -> None:
        self.query_one("#start", Button).disabled = False

    def _mark_done(self) -> None:
        table = self.query_one("#plan", DataTable)
        for row_index, p in enumerate(self.planned):
            table.update_cell_at((row_index, 2), "ready")
        self.query_one("#start", Button).disabled = True


def _chat_name(key: str | None) -> str:
    if not key:
        return "none"
    return next(m.name for m in CHAT_MODELS if m.key == key)


def _image_name(key: str | None) -> str:
    if not key:
        return "none"
    return next(m.name for m in IMAGE_MODELS if m.key == key)


def _mark(options: list[tuple[str, str]], hw: Hardware) -> list[tuple[str, str]]:
    """Mark the options that will not run here, so people can see why before picking them."""
    marked = []
    for label, key in options:
        if key == "none":
            marked.append((label, key))
            continue
        try:
            m = chat_model(key)
            fit = chat_fit(m, hw)
        except KeyError:
            fit = image_fit(image_model(key), hw)
        suffix = "" if fit.usable else "  [will not run here]"
        marked.append((label + suffix, key))
    return marked


class DentApp(App):
    CSS_PATH = "app.tcss"
    TITLE = "Dent"
    BINDINGS = [("q", "quit", "Quit")]

    def __init__(self, settings_path: Path = settings_mod.CONFIG_PATH) -> None:
        super().__init__()
        self._settings_path = settings_path
        self.settings = settings_mod.load(settings_path)

    def save_settings(self) -> None:
        settings_mod.save(self.settings, self._settings_path)

    def on_mount(self) -> None:
        self.push_screen(HomeScreen())
