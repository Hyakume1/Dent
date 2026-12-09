"""The Dent terminal app: main menu, saved configurations, custom build, downloads.

Flow: Configurations lists the configurations the user saved. Opening one
makes it the active configuration and goes to the download screen, which
fetches whatever is missing. Custom build creates or replaces a saved
configuration; each slot takes a catalog model or a path to a model the user
already has. Nothing is downloaded until the user presses Start.
"""

from __future__ import annotations

import threading
from pathlib import Path

from textual import on, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import (
    Checkbox,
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
from .hardware import Hardware, detect
from .profiles import Profile, plan_downloads, recommended_defaults
from .recommend import chat_fit, image_fit, recommend
from .refs import (
    CHAT_OPTIONS,
    catalog_ref,
    IMAGE_OPTIONS,
    PlannedFile,
    check_chat_path,
    check_image_path,
    display_name,
    is_ready,
    kind_of,
    location_of,
    path_ref,
)
from .bandwidth import describe, measure_copy_gbps, resolve
from .runtime import BenchmarkError, benchmark, find_llama_bench
from .speed import speed_label
from .catalog import chat_model, image_model
from .settings import Settings
from rich.markup import escape
from .chat import ChatError, ChatServer, chat_file, find_llama_server
from .refs import is_ready, display_name
import os
from .agent import SYSTEM_PROMPT, Permissions, ToolError, inside, run_agent_turn, undo_last
from .imagegen import DEFAULT_STRENGTH, ImageError, build_command, find_sd_cli, generate, image_files
from . import conversations as convs
from datetime import datetime
from .help import as_text

NONE = "none"


def current_hardware(s: Settings) -> Hardware:
    hw = detect(s.model_path).with_override(s.gpu_vram_gib)
    if s.ram_copy_for == hw.fingerprint:
        hw = hw.with_measured_ram(s.ram_copy_gbps)
    return hw.with_speed_tests(s.speed_tests.get(hw.fingerprint, {}))


def active_profile(s: Settings) -> Profile | None:
    if not s.profile:
        return None
    return Profile(s.profile, s.base_model, s.higher_model, s.image_model)


def _bench_summary(s: Settings, hw: Hardware) -> str:
    binary = find_llama_bench(s.llama_bench_path)
    lines = [
        f"llama-bench: {binary}" if binary
        else "llama-bench: NOT FOUND. Speeds are estimates. llama.cpp is a prerequisite: see the README"
    ]
    measured = {k: v for k, v in hw.speed_tests.items()}
    for key, value in measured.items():
        lines.append(f"  measured {key}: {value:.1f} tok/s")
    return "\n".join(lines)


def _saved(s: Settings, name: str) -> dict | None:
    return next((c for c in s.saved_configs if c["name"] == name), None)


class DentScreen(Screen):
    BINDINGS = [("escape", "app.pop_screen", "Back")]


class HomeScreen(DentScreen):
    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="home"):
            with Vertical(id="menu-col"):
                yield Label("Main menu", classes="title")
                yield ListView(
                    ListItem(Label("Chat"), id="go-chat"),
                    ListItem(Label("Conversations"), id="go-conversations"),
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
        if current_hardware(self.app.settings).ram_copy_gbps is None:
            self.app.start_measurement()

    def on_screen_resume(self) -> None:
        self.refresh_status()

    def refresh_status(self) -> None:
        s = self.app.settings
        hw = current_hardware(s)
        self.query_one("#hw-summary", Static).update("\n".join(hw.summary_lines()))
        profile = active_profile(s)
        if profile is None:
            text = "None yet. Open Configurations, or make one in Custom build."
        else:
            text = (
                f"{profile.name}\n"
                f"Base    {display_name(profile.base)}\n"
                f"Higher  {display_name(profile.higher)}\n"
                f"Image   {display_name(profile.image, image=True)}"
            )
        self.query_one("#active-summary", Static).update(text)

    @on(ListView.Selected, "#menu")
    def menu_chosen(self, event: ListView.Selected) -> None:
        target = event.item.id
        if target == "go-chat":
            self.app.push_screen(ChatScreen())
        elif target == "go-conversations":
            self.app.push_screen(ConversationsScreen(), self._open_conversation)
        elif target == "go-configs":
            self.app.push_screen(ConfigurationsScreen())
        elif target == "go-custom":
            self.app.push_screen(CustomScreen())
        elif target == "go-hardware":
            self.app.push_screen(HardwareScreen())
        elif target == "go-downloads":
            self.app.push_screen(DownloadScreen())
        elif target == "go-quit":
            self.app.exit()


    def _open_conversation(self, conversation_id: str | None) -> None:
        conv = convs.load(conversation_id) if conversation_id else None
        if conv is not None:
            self.app.push_screen(ChatScreen(conversation=conv))


class ConfigurationsScreen(DentScreen):
    BINDINGS = [
        ("escape", "app.pop_screen", "Back"),
        ("x", "delete", "Delete saved configuration"),
    ]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Label("", id="hint", classes="hint")
        yield DataTable(id="configs", cursor_type="row")
        yield Label("", id="message", classes="error")
        yield Footer()

    def on_mount(self) -> None:
        self.refresh_table()

    def refresh_table(self) -> None:
        s = self.app.settings
        table = self.query_one("#configs", DataTable)
        table.clear(columns=True)
        table.add_columns("Name", "Base", "Higher", "Image", "Ready")
        if not s.saved_configs:
            self.query_one("#hint", Label).update(
                "You have no saved configurations yet. Use Custom build to make one."
            )
            table.display = False
            return
        table.display = True
        self.query_one("#hint", Label).update(
            "Your saved configurations. Enter opens one for download. x removes it from the list (files stay on disk)."
        )
        model_dir = s.model_path
        for c in s.saved_configs:
            ready = (
                is_ready(c["base"], image=False, model_dir=model_dir)
                and is_ready(c.get("higher"), image=False, model_dir=model_dir)
                and is_ready(c.get("image"), image=True, model_dir=model_dir)
            )
            table.add_row(
                c["name"],
                display_name(c["base"]),
                display_name(c.get("higher")),
                display_name(c.get("image"), image=True),
                "yes" if ready else "needs download",
                key=c["name"],
            )
        table.focus()

    @on(DataTable.RowSelected, "#configs")
    def chosen(self, event: DataTable.RowSelected) -> None:
        entry = _saved(self.app.settings, str(event.row_key.value))
        if entry is None:
            return
        s = self.app.settings
        s.profile = entry["name"]
        s.base_model, s.higher_model, s.image_model = entry["base"], entry.get("higher"), entry.get("image")
        self.app.save_settings()
        self.app.push_screen(DownloadScreen())

    def action_delete(self) -> None:
        table = self.query_one("#configs", DataTable)
        if not self.app.settings.saved_configs or table.row_count == 0:
            return
        row_key = table.coordinate_to_cell_key(table.cursor_coordinate).row_key
        name = str(row_key.value)
        s = self.app.settings
        s.saved_configs = [c for c in s.saved_configs if c["name"] != name]
        if s.profile == name:
            s.profile = s.base_model = s.higher_model = s.image_model = None
        self.app.save_settings()
        self.query_one("#message", Label).update(f"Removed '{name}' from the list. Its model files were not deleted.")
        self.refresh_table()


class CustomScreen(DentScreen):
    def compose(self) -> ComposeResult:
        yield Header()
        s = self.app.settings
        hw = current_hardware(s)
        defaults = recommended_defaults(hw)
        yield Label(
            "Pick a model for each slot, or type the path to a model you already have. "
            "A path wins over the list. Options that will not run on this computer are marked.",
            classes="hint",
        )
        with Horizontal(classes="buttons"):
            yield Button("Choose for me", variant="success", id="choose")
        yield Label("Name")
        yield Input(placeholder="e.g. Everyday", id="name")
        yield Label("Base chat model")
        yield Select(_mark(CHAT_OPTIONS, hw, image=False), value=defaults.base or Select.NULL,
                     allow_blank=True, prompt="Choose a base model", id="base")
        yield Input(placeholder="or path to a .gguf file you already have", id="base-path")
        yield Label("Higher chat model")
        yield Select(_mark(CHAT_OPTIONS + [("No higher model", NONE)], hw, image=False),
                     value=defaults.higher or NONE, allow_blank=False, id="higher")
        yield Input(placeholder="or path to a .gguf file you already have", id="higher-path")
        yield Checkbox("Include an image model (optional)", value=bool(s.image_model), id="image-on")
        yield Label("Image model")
        yield Select(_mark(IMAGE_OPTIONS + [("No image model", NONE)], hw, image=True),
                     value=(s.image_model or defaults.image or NONE), allow_blank=False, id="image",
                     disabled=not bool(s.image_model))
        yield Input(placeholder="or a folder with the image model files, or a .safetensors checkpoint",
                    id="image-path", disabled=not bool(s.image_model))
        yield Label("", id="advice", classes="hint")
        yield Label("", id="error", classes="error")
        with Horizontal(classes="buttons"):
            yield Button("Save and continue", variant="primary", id="save")
            yield Button("Back", id="back")
        yield Footer()

    @on(Checkbox.Changed, "#image-on")
    def toggle_image(self, event: Checkbox.Changed) -> None:
        on = event.value
        self.query_one("#image", Select).disabled = not on
        self.query_one("#image-path", Input).disabled = not on

    @on(Button.Pressed, "#choose")
    def choose_for_me(self) -> None:
        """Read this computer's specs, pick a base, higher and image model, and say why."""
        s = self.app.settings
        hw = current_hardware(s)
        rec = recommend(hw)
        self.query_one("#base", Select).value = catalog_ref(rec.base.key) if rec.base else Select.NULL
        self.query_one("#higher", Select).value = catalog_ref(rec.higher.key) if rec.higher else NONE
        self.query_one("#image", Select).value = catalog_ref(rec.image.key) if rec.image else NONE
        image_on = self.query_one("#image-on", Checkbox).value
        for path_id in ("base-path", "higher-path", "image-path"):
            self.query_one(f"#{path_id}", Input).value = ""
        if not self.query_one("#name", Input).value.strip():
            self.query_one("#name", Input).value = "Choose for me"
        lines = []
        if rec.base:
            lines.append(f"Base: {rec.base.name}, about {rec.base_tokens_per_second:.0f} tokens/s. Fast everyday model.")
        if rec.higher:
            lines.append(
                f"Higher: {rec.higher.name}, about {rec.higher_tokens_per_second:.0f} tokens/s. "
                "Slower, but much more capable."
            )
        if rec.image and not image_on:
            lines.append(
                f"Image generation is optional. {rec.image.name} would run here: "
                "tick 'Include an image model' to use it."
            )
        elif not rec.image:
            lines.append("No image model fits this computer, so image generation stays off.")
        lines.extend(n for n in rec.notes if "optional" not in n)
        self.query_one("#advice", Label).update("\n".join(lines))
        self.query_one("#error", Label).update("")

    def _slot(self, select_id: str, path_id: str, image: bool) -> tuple[str | None, str | None]:
        """Returns (ref, error). A typed path wins over the list."""
        typed = self.query_one(f"#{path_id}", Input).value.strip()
        if typed:
            location = str(Path(typed).expanduser())
            problem = check_image_path(location) if image else check_chat_path(location)
            if problem:
                return None, problem
            return path_ref(location), None
        value = self.query_one(f"#{select_id}", Select).value
        if value in (NONE, Select.NULL) or not isinstance(value, str):
            return None, None
        return value, None

    @on(Button.Pressed, "#save")
    def save(self) -> None:
        error = self.query_one("#error", Label)
        name = self.query_one("#name", Input).value.strip()
        if not name:
            error.update("Give the configuration a name.")
            return
        base, problem = self._slot("base", "base-path", image=False)
        if problem:
            error.update(f"Base model: {problem}")
            return
        if base is None:
            error.update("Pick a base model or give a path to one.")
            return
        higher, problem = self._slot("higher", "higher-path", image=False)
        if problem:
            error.update(f"Higher model: {problem}")
            return
        image, problem = (None, None)
        if self.query_one("#image-on", Checkbox).value:
            image, problem = self._slot("image", "image-path", image=True)
        if problem:
            error.update(f"Image model: {problem}")
            return

        s = self.app.settings
        entry = {"name": name, "base": base, "higher": higher, "image": image}
        s.saved_configs = [c for c in s.saved_configs if c["name"] != name] + [entry]
        s.profile, s.base_model, s.higher_model, s.image_model = name, base, higher, image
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
        yield Static("\n".join(describe(resolve(hw))), id="bw-details")
        with Horizontal(classes="buttons"):
            yield Button("Measure memory speed again", id="measure")
        yield Label(
            "Speeds are estimates from these figures. They are not a benchmark of the model itself.",
            classes="hint",
        )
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
        yield Label(
            "Real speed test: needs llama-bench from llama.cpp. Leave the path empty if it is on your PATH "
            "or in ~/llama.cpp/build*/bin.",
            classes="hint",
        )
        yield Input(value=s.llama_bench_path or "", placeholder="path to llama-bench (optional)", id="bench-path")
        yield Static(_bench_summary(s, hw), id="bench-status")
        bench_bar = ProgressBar(id="bench-bar", total=None, show_eta=False)
        bench_bar.display = False  # shown only while a speed test runs
        yield bench_bar
        with Horizontal(classes="buttons"):
            yield Button("Measure speed of my configuration", id="bench")
        yield Label("", id="error", classes="error")
        with Horizontal(classes="buttons"):
            yield Button("Save", variant="primary", id="save")
            yield Button("Back", id="back")
        yield Footer()

    @on(Button.Pressed, "#bench")
    def bench(self) -> None:
        raw = self.query_one("#bench-path", Input).value.strip()
        s = self.app.settings
        s.llama_bench_path = raw or None
        self.app.save_settings()
        self.set_bench_status("Starting the speed test...", busy=True)
        self.app.start_speed_tests()

    def set_bench_status(self, text: str, busy: bool = True) -> None:
        self.query_one("#bench-status", Static).update(text)
        self.query_one("#bench-bar", ProgressBar).display = busy
        self.query_one("#bench", Button).disabled = busy

    @on(Button.Pressed, "#measure")
    def measure(self) -> None:
        self.query_one("#bw-details", Static).update("Measuring memory speed...")
        self.app.start_measurement()

    def refresh_status(self) -> None:
        hw = current_hardware(self.app.settings)
        self.query_one("#hw-details", Static).update("\n".join(hw.summary_lines()))
        self.query_one("#bw-details", Static).update("\n".join(describe(resolve(hw))))
        self.query_one("#bench-status", Static).update(_bench_summary(self.app.settings, hw))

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
        self.planned: list[PlannedFile] = []
        self._cancel = False
        self._problems: list[str] = []
        table = self.query_one("#plan", DataTable)
        table.add_columns("File", "Size", "Status")
        s = self.app.settings
        profile = active_profile(s)
        if profile is None:
            self.query_one("#plan-title", Label).update("Nothing selected yet.")
            self.query_one("#start", Button).disabled = True
            return
        self.query_one("#plan-title", Label).update(f"Configuration: {profile.name}")
        self.planned = plan_downloads(s, profile)
        self._check_paths(profile)
        self._show_plan()

    def _check_paths(self, profile: Profile) -> None:
        checks = [
            (profile.base, False, "Base model"),
            (profile.higher, False, "Higher model"),
            (profile.image, True, "Image model"),
        ]
        for ref, image, role in checks:
            if ref and kind_of(ref) == "path":
                location = location_of(ref)
                problem = check_image_path(location) if image else check_chat_path(location)
                if problem:
                    self._problems.append(f"{role}: {problem}")

    def _show_plan(self) -> None:
        table = self.query_one("#plan", DataTable)
        if table.row_count:
            table.clear()
        for p in self.planned:
            table.add_row(p.label, f"{p.file.size_bytes / 2**30:.2f} GiB", "ready" if p.present else "to download")
        missing = [p for p in self.planned if not p.present]
        status = self.query_one("#status", Label)
        start = self.query_one("#start", Button)
        if self._problems:
            status.update(" ".join(self._problems))
            start.disabled = True
        elif not missing:
            status.update("Everything for this configuration is ready.")
            start.disabled = True
        else:
            total = sum(p.file.size_bytes for p in missing)
            status.update(
                f"{len(missing)} file(s) to download, {total / 2**30:.1f} GiB in total. "
                f"Saved in {self.app.settings.model_path}"
            )
            start.disabled = False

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
        missing = [p for p in self.planned if not p.present]
        total = sum(p.file.size_bytes for p in missing) or 1
        finished = 0

        for index, item in enumerate(missing, start=1):
            base_done = finished

            def progress(done: int, size: int, label=item.label, base_done=base_done, index=index) -> None:
                overall = (base_done + done) / total * 100
                self.app.call_from_thread(
                    self._set_progress,
                    overall,
                    f"{index}/{len(missing)} {label}: {done / 2**20:.0f} of {size / 2**20:.0f} MiB",
                )

            try:
                download.fetch(item.file, item.dest, progress, lambda: self._cancel)
            except Exception as e:  # network or disk errors: report and stop; the .part file is kept for resume
                self.app.call_from_thread(self._set_status, f"Stopped: {e}")
                self.app.call_from_thread(self._enable_start)
                return
            finished += item.file.size_bytes

        self.app.call_from_thread(self._set_progress, 100.0, "All files downloaded.")
        self.app.call_from_thread(self._refresh_after_download)

    def _set_progress(self, percent: float, text: str) -> None:
        self.query_one("#bar", ProgressBar).update(progress=percent)
        self.query_one("#status", Label).update(text)

    def _set_status(self, text: str) -> None:
        self.query_one("#status", Label).update(text)

    def _enable_start(self) -> None:
        self.query_one("#start", Button).disabled = False

    def _refresh_after_download(self) -> None:
        self.planned = plan_downloads(self.app.settings, active_profile(self.app.settings))
        self._show_plan()


def _mark(options: list[tuple[str, str]], hw: Hardware, image: bool) -> list[tuple[str, str]]:
    """Add this computer's speed to each chat option, or mark it if it will not run here."""
    marked = []
    for label, ref in options:
        if kind_of(ref) != "catalog":
            marked.append((label, ref))
            continue
        key = location_of(ref)
        if image:
            usable = image_fit(image_model(key), hw).usable
            suffix = "" if usable else "  [will not run here]"
        else:
            model = chat_model(key)
            usable = chat_fit(model, hw).usable
            if usable:
                suffix = f"  {speed_label(model, hw)}"
            else:
                suffix = "  [will not run here]"
        marked.append((label + suffix, ref))
    return marked


class ApprovalScreen(ModalScreen[str]):
    """Asks before the agent writes a file or runs a command."""

    BINDINGS = [("escape", "deny", "Deny")]

    def __init__(self, kind: str, description: str) -> None:
        super().__init__()
        self.kind = kind
        self.description = description

    def compose(self) -> ComposeResult:
        what = {"run": "run a command", "image": "make an image"}.get(self.kind, "change a file")
        with Vertical(id="approval"):
            yield Static(f"The agent wants to {what}:", classes="title")
            yield Static(escape(self.description), id="approval-text")
            with Horizontal(classes="buttons"):
                yield Button("Allow once", variant="primary", id="once")
                yield Button(f"Allow all {self.kind} actions this session", id="session")
                yield Button("Deny", variant="error", id="deny")

    @on(Button.Pressed)
    def answered(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id)

    def action_deny(self) -> None:
        self.dismiss("deny")


class LiveServer:
    """What the agent talks to: whichever chat server is loaded now. Making a picture unloads and
    reloads the chat model, so a reference taken at the start of a turn would be stale."""

    def __init__(self, app: "DentApp") -> None:
        self.app = app

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        server = self.app.chat_server
        if server is None:
            raise ChatError("The chat model is not loaded.")
        return server.complete(messages, tools)


class PlanScreen(ModalScreen[tuple]):
    """The strong model's plan, with the choices Vega offers: implement, keep, revise, or stop."""

    BINDINGS = [("escape", "stop", "Stop")]

    def __init__(self, plan: str, fast: str, strong: str) -> None:
        super().__init__()
        self.plan = plan
        self.fast = fast
        self.strong = strong

    def compose(self) -> ComposeResult:
        with Vertical(id="plan-panel"):
            yield Static(f"Plan from {self.strong}", classes="title")
            yield VerticalScroll(Static(escape(self.plan), id="plan-text"), id="plan-scroll")
            yield Input(placeholder="Changes to ask for (only for Revise)", id="changes")
            with Horizontal(classes="buttons"):
                yield Button(f"Implement with {self.fast}", variant="primary", id="implement")
                yield Button(f"Keep {self.strong} to implement", id="keep")
                yield Button("Revise", id="revise")
                yield Button("Stop here", variant="error", id="stop")

    @on(Button.Pressed)
    def answered(self, event: Button.Pressed) -> None:
        changes = self.query_one("#changes", Input).value.strip()
        self.dismiss((event.button.id, changes))

    def action_stop(self) -> None:
        self.dismiss(("stop", ""))


class ConfirmScreen(ModalScreen[bool]):
    BINDINGS = [("escape", "no", "No")]

    def __init__(self, question: str) -> None:
        super().__init__()
        self.question = question

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm"):
            yield Static(escape(self.question), id="confirm-text")
            with Horizontal(classes="buttons"):
                yield Button("Delete", variant="error", id="yes")
                yield Button("Cancel", variant="primary", id="no")

    @on(Button.Pressed)
    def answered(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")

    def action_no(self) -> None:
        self.dismiss(False)


class ConversationsScreen(ModalScreen[str]):
    """Saved conversations, newest first. Returns the id of the one to open, or None."""

    BINDINGS = [("escape", "close", "Close"), ("d", "delete", "Delete")]

    def compose(self) -> ComposeResult:
        with Vertical(id="conversations-panel"):
            yield Static("Saved conversations", classes="title")
            yield Static("", id="conversations-empty")
            yield DataTable(id="conversations", cursor_type="row")
            with Horizontal(classes="buttons"):
                yield Button("Open", variant="primary", id="open")
                yield Button("Delete", variant="error", id="delete")
                yield Button("Close", id="close")

    def on_mount(self) -> None:
        self._refresh()

    def _refresh(self) -> None:
        self._items = convs.list_all()
        table = self.query_one("#conversations", DataTable)
        table.clear(columns=True)
        table.add_columns("Title", "Last used", "Messages", "Model")
        for conv in self._items:
            messages = len(convs.visible_messages(conv.get("history", [])))
            model = display_name(conv.get("ref")) if conv.get("ref") else conv.get("which", "")
            table.add_row(conv.get("title") or "(untitled)", (conv.get("updated") or "")[:16].replace("T", " "),
                          str(messages), model)
        empty = self.query_one("#conversations-empty", Static)
        empty.update("" if self._items else "No saved conversations yet. Each chat is saved after its first reply.")
        table.display = bool(self._items)
        self.query_one("#open", Button).disabled = not self._items
        self.query_one("#delete", Button).disabled = not self._items

    def _selected(self):
        table = self.query_one("#conversations", DataTable)
        if not self._items or table.cursor_row is None:
            return None
        return self._items[table.cursor_row]

    @on(DataTable.RowSelected, "#conversations")
    def open_row(self) -> None:
        conv = self._selected()
        if conv:
            self.dismiss(conv["id"])

    @on(Button.Pressed, "#open")
    def open_button(self) -> None:
        self.open_row()

    @on(Button.Pressed, "#close")
    def close_button(self) -> None:
        self.dismiss(None)

    def action_close(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#delete")
    def delete_button(self) -> None:
        self.action_delete()

    def action_delete(self) -> None:
        conv = self._selected()
        if conv is None:
            return

        def decided(yes: bool) -> None:
            if yes:
                convs.delete(conv["id"])
                self._refresh()

        self.app.push_screen(ConfirmScreen(f"Delete \"{conv.get('title') or 'this conversation'}\"? "
                                           "It cannot be undone."), decided)


class CommandsScreen(ModalScreen[None]):
    """The guide to every command and capability. Opened from the Commands button in chat."""

    BINDINGS = [("escape", "close", "Close")]

    def compose(self) -> ComposeResult:
        with Vertical(id="commands-panel"):
            yield Static("Commands and capabilities", classes="title")
            yield VerticalScroll(Static(as_text(), id="commands-text"), id="commands-scroll")
            with Horizontal(classes="buttons"):
                yield Button("Close", variant="primary", id="close")

    @on(Button.Pressed, "#close")
    def close_pressed(self) -> None:
        self.dismiss(None)

    def action_close(self) -> None:
        self.dismiss(None)


# Overclock (as in Vega): the stronger model is brought in for one task. It is slow, so it is
# asked to be economical and to plan in short steps; the plan is approved before anything changes.
OC_BRIEF = ("[OVERCLOCK -- you are the stronger model, brought in because this task needs more care. "
            "You are slow, so be economical: think in short steps, read only the code involved, check "
            "your hypothesis with one tool call, then give a plan of at most about 12 lines that names "
            "the exact files, functions and the change. A faster model will implement it once the user "
            "approves.]\n\n")


class ChatScreen(DentScreen):
    """Talk to the base or higher model of the active configuration."""

    def __init__(self, which: str = "base", conversation: dict | None = None) -> None:
        super().__init__()
        self.which = which
        self.history: list[dict] = []
        self.busy = False
        self._stop_reply = threading.Event()
        self._closed = False
        self.permissions = Permissions()
        self.extra_dirs: list[Path] = []     # folders added with /add-dir, after the main one
        self.chat_id: str | None = None      # set once the conversation is saved
        self.title = ""
        self.created: str | None = None
        self._pending = conversation         # restored in on_mount

    def ref(self) -> str | None:
        s = self.app.settings
        return s.base_model if self.which == "base" else s.higher_model

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(id="chat"):
            yield Static(id="chat-status")
            yield VerticalScroll(id="messages")
            yield Checkbox("Agent: read files, and change files or run commands only with your approval",
                           id="agent-on")
            yield Input(value=os.getcwd(), placeholder="Folder the agent works in", id="workspace",
                        disabled=True)
            yield Input(placeholder="Type a message and press Enter", id="prompt", disabled=True)
            with Horizontal(id="chat-buttons"):
                yield Button("Stop", id="stop", disabled=True)
                yield Button("Redo", id="redo")
                yield Button("Higher model", id="switch")
                yield Button("New chat", id="reset")
                yield Button("Unload", id="unload")
                yield Button("History", id="history")
                yield Button("Overclock", id="overclock")
                yield Button("Commands", id="commands")
        yield Footer()

    def on_mount(self) -> None:
        if self._pending is not None:
            self._restore(self._pending)
            self._pending = None
        ref = self.ref()
        if ref is None or not is_ready(ref, False, self.app.settings.model_path):
            self.set_status(
                "Chat needs a configuration with its base model downloaded.\n"
                "1. Open Configurations, or make one in Custom build.\n"
                "2. Open Downloads and start the download.\n"
                "3. Come back to Chat."
            )
            self.query_one("#switch", Button).disabled = True
            self.query_one("#unload", Button).disabled = True
            return
        self.query_one("#switch", Button).disabled = self.app.settings.higher_model is None
        self.start_model()

    def on_unmount(self) -> None:
        # Leaving the chat saves it and unloads the model, even if it was still loading.
        self._save_chat()
        self._closed = True
        self._stop_reply.set()
        self.app.stop_chat_server()

    def set_status(self, text: str) -> None:
        self.query_one("#chat-status", Static).update(text)

    def _set_ready(self, ready: bool, text: str) -> None:
        self.set_status(text)
        prompt = self.query_one("#prompt", Input)
        prompt.disabled = not ready
        self.query_one("#unload", Button).label = "Unload model" if ready else "Load model"
        self.query_one("#unload", Button).disabled = False
        if ready:
            prompt.focus()

    @work(thread=True, exclusive=True, group="chat-load")
    def start_model(self) -> None:
        s = self.app.settings
        ref = self.ref()
        name = display_name(ref)
        binary = find_llama_server()
        if binary is None:
            self.app.call_from_thread(
                self._set_ready, False,
                "llama-server not found. llama.cpp is a prerequisite: build it (see the README), then open Chat again.")
            return
        self.app.call_from_thread(self._set_ready, False, f"Loading {name}... big models take a minute.")
        try:
            self.app.start_chat_server(binary, chat_file(ref, s.model_path))
            self.app.chat_server.wait_until_ready(cancelled=lambda: self._closed)
        except ChatError as e:
            if self._closed:
                self.app.stop_chat_server()
            else:
                self.app.call_from_thread(self._set_ready, False, f"Could not load {name}: {e}")
            return
        if self._closed:  # left the screen while loading
            self.app.stop_chat_server()
            return
        self.app.call_from_thread(self._set_ready, True, f"{name} is ready. Type a message below.")

    @on(Checkbox.Changed, "#agent-on")
    def toggle_agent(self, event: Checkbox.Changed) -> None:
        self.query_one("#workspace", Input).disabled = not event.value

    @on(Input.Submitted, "#prompt")
    def send(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if not text:
            return
        if text.startswith("/"):
            event.input.value = ""
            self.run_typed_command(text)
            return
        if self.busy or self.app.chat_server is None:
            return
        event.input.value = ""
        self._submit(text)

    # ---- typed commands: /help, /status, ... (listed in the Commands guide) ----

    def run_typed_command(self, line: str) -> None:
        name, _, arg = line[1:].strip().partition(" ")
        arg = arg.strip()
        handler = TYPED_COMMANDS.get(name)
        if handler is None:
            self._note(f"Unknown command /{name}. Type /help to see them all.")
            return
        if self.busy and name not in ALWAYS_ALLOWED:
            self._note(f"Wait for the reply to finish, or press Stop, then /{name}.")
            return
        handler(self, arg)

    def cmd_help(self, arg: str) -> None:
        self.app.push_screen(CommandsScreen())

    def cmd_clear(self, arg: str) -> None:
        self.new_chat()
        self._note("Started a new chat. The agent's folder and approvals are unchanged.")

    def cmd_retry(self, arg: str) -> None:
        self.redo()

    def cmd_model(self, arg: str) -> None:
        wanted = arg or ("higher" if self.which == "base" else "base")
        if wanted not in ("base", "higher"):
            self._note("Use /model base or /model higher.")
            return
        if wanted == self.which:
            self._note(f"Already using the {self.which} model.")
            return
        if wanted == "higher" and not self.app.settings.higher_model:
            self._note("This configuration has no higher model. Set one in Custom build.")
            return
        self.switch_model()

    def cmd_status(self, arg: str) -> None:
        from .refs import location_of, kind_of
        from .chat import CONTEXT_TOKENS
        s = self.app.settings
        ref = self.ref()
        hw = current_hardware(s)
        measured = None
        if kind_of(ref) == "catalog":
            measured = s.speed_tests.get(hw.fingerprint, {}).get(location_of(ref))
        chars = sum(len(m.get("content") or "") for m in self.history)
        lines = [
            f"Model: {display_name(ref)} ({self.which}). Loaded: {'yes' if self.app.chat_server else 'no'}.",
            f"Speed: {f'{measured:.1f} tok/s measured' if measured else 'not measured on this machine'}.",
            f"Conversation: {len(self.history)} messages, about {chars // 4} of {CONTEXT_TOKENS} tokens.",
            f"Agent: {'on' if self.query_one('#agent-on', Checkbox).value else 'off'}. "
            f"Folder: {self.query_one('#workspace', Input).value or '.'}"
            + (f". Also: {', '.join(str(d) for d in self.extra_dirs)}" if self.extra_dirs else "") + ".",
            f"Plan mode: {'on (read only)' if self.permissions.plan_mode else 'off'}. "
            f"Allowed for this session: {', '.join(sorted(self.permissions.allowed_for_session)) or 'nothing extra'}.",
            f"Changes that /undo can revert: {len(self.permissions.changes)}.",
        ]
        self._note("\n".join(lines))

    def cmd_export(self, arg: str) -> None:
        if not self.history:
            self._note("Nothing to export yet.")
            return
        target = Path(arg).expanduser() if arg else (
            Path.home() / "dent-chats" / f"chat-{datetime.now():%Y%m%d-%H%M%S}.md")
        lines = ["# Dent chat", ""]
        for m in self.history:
            if m["role"] in ("user", "assistant") and m.get("content"):
                who = "You" if m["role"] == "user" else "Model"
                lines += [f"## {who}", "", m["content"].strip(), ""]
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\n".join(lines), encoding="utf-8")
        except OSError as e:
            self._note(f"Could not save: {e}")
            return
        self._note(f"Saved the conversation to {target}")

    def cmd_copy(self, arg: str) -> None:
        last = next((m["content"] for m in reversed(self.history)
                     if m["role"] == "assistant" and m.get("content")), None)
        if last is None:
            self._note("No reply to copy yet.")
            return
        self.app.copy_to_clipboard(last)
        self._note("Copied the last reply to the clipboard.")

    def cmd_compact(self, arg: str) -> None:
        if not self.history:
            self._note("Nothing to compact yet.")
            return
        self._set_busy(True)
        self._note("Compacting the conversation...")
        self.compact_history()

    @work(thread=True, exclusive=True, group="chat-compact")
    def compact_history(self) -> None:
        try:
            self._compact_now(self.app.chat_server)
            self.app.call_from_thread(self._note, "Compacted. The model now works from this summary:\n"
                                      + self.history[1]["content"].split("\n", 1)[-1])
        except ChatError as e:
            self.app.call_from_thread(self._note, f"Could not compact: {e}")
        self.app.call_from_thread(self._save_chat)
        self.app.call_from_thread(self._set_busy, False)

    def _compact_now(self, server) -> None:
        """Replace the conversation with a summary written by `server`. Raises ChatError."""
        system = [m for m in self.history[:1] if m.get("role") == "system"]
        turns = [m for m in self.history if m["role"] in ("user", "assistant") and m.get("content")]
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in turns)[-6000:]
        ask = [{"role": "user", "content":
                "Summarize this conversation in under 200 words. Keep facts, names, file paths, "
                "decisions and open tasks.\n\n" + transcript}]
        summary = (server.complete(ask).get("content") or "").strip() or "(no summary)"
        self.history = system + [
            {"role": "user", "content": "Summary of our earlier conversation:\n" + summary},
            {"role": "assistant", "content": "Understood. I have the summary and will continue from it."},
        ]

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.query_one("#stop", Button).disabled = not busy
        prompt = self.query_one("#prompt", Input)
        prompt.disabled = busy
        if not busy:
            prompt.focus()

    def cmd_undo(self, arg: str) -> None:
        self._note(undo_last(self.permissions))

    def cmd_plan(self, arg: str) -> None:
        if arg in ("on", "off", ""):
            self.permissions.plan_mode = (arg == "on") if arg else not self.permissions.plan_mode
        else:
            self._note("Use /plan on, /plan off, or /plan to switch.")
            return
        if self.permissions.plan_mode:
            self._note("Plan mode on: the agent can read files but will not change or run anything. "
                       "Turn it off with /plan off.")
        else:
            self._note("Plan mode off: the agent can change files and run commands, with your approval.")

    def cmd_permissions(self, arg: str) -> None:
        if arg == "reset":
            self.permissions.reset()
            self._note("Cleared the session approvals. The agent will ask again.")
            return
        allowed = ", ".join(sorted(self.permissions.allowed_for_session)) or "nothing"
        self._note(f"Allowed for this session: {allowed}. Plan mode: "
                   f"{'on' if self.permissions.plan_mode else 'off'}. Reset with /permissions reset.")

    def cmd_add_dir(self, arg: str) -> None:
        if not arg:
            self._note("Use /add-dir <folder>. The agent can then work in it too.")
            return
        folder = Path(arg).expanduser().resolve()
        if not folder.is_dir():
            self._note(f"{arg} is not a folder.")
            return
        if folder not in self.extra_dirs:
            self.extra_dirs.append(folder)
        self._note(f"The agent can now also work in {folder}.")

    def cmd_doctor(self, arg: str) -> None:
        from .doctor import run_checks
        results = run_checks()
        missing = [f"{name}: {detail}" for name, ok, required, detail in results if not ok]
        if not missing:
            self._note("Everything Dent needs is in place.")
        else:
            self._note("Missing:\n" + "\n".join(missing))

    def cmd_config(self, arg: str) -> None:
        self.app.push_screen(HardwareScreen())

    def _submit(self, text: str) -> None:
        self.busy = True
        self._stop_reply.clear()
        self.query_one("#prompt", Input).disabled = True
        self.query_one("#stop", Button).disabled = False
        self.add_message("You", text)
        self.history.append({"role": "user", "content": text})
        reply = self.add_message("Model", "...")
        if self.query_one("#agent-on", Checkbox).value:
            self.agent_reply(reply)
        else:
            self.stream_reply(list(self.history), reply)

    @on(Button.Pressed, "#redo")
    def redo(self) -> None:
        """Drop the last reply (and its tool steps) and ask the same question again."""
        if self.busy or self.app.chat_server is None:
            return
        last_user = max((i for i, m in enumerate(self.history) if m["role"] == "user"), default=None)
        if last_user is None:
            self.set_status("Nothing to redo yet. Send a message first.")
            return
        text = self.history[last_user]["content"]
        del self.history[last_user:]
        box = self.query_one("#messages", VerticalScroll)
        children = list(box.children)
        last_you = max((i for i, w in enumerate(children) if "you" in w.classes), default=None)
        if last_you is not None:
            for widget in children[last_you:]:
                widget.remove()
        self._submit(text)

    def _note(self, line: str) -> None:
        box = self.query_one("#messages", VerticalScroll)
        box.mount(Static(escape(line), classes="note"))
        box.scroll_end(animate=False)

    @work(thread=True, exclusive=True, group="chat-agent")
    def _image_maker(self):
        """The make_image tool, offered only when this configuration has an image model."""
        return self._make_image if self.app.settings.image_model else None

    def _make_image(self, args: dict, roots: list[Path]) -> str:
        """Runs in the agent's worker thread. Unloads the chat model to free the GPU, makes the
        picture, then loads the same chat model again, even when making it failed."""
        settings = self.app.settings
        prompt = (args.get("prompt") or "").strip()
        if not prompt:
            raise ToolError("Say what the picture should show.")
        file = (args.get("file") or "").strip()
        if not file:
            raise ToolError("Give a file name for the picture, for example images/picture.png.")
        output = inside(roots, file)
        if output.suffix.lower() != ".png":
            raise ToolError("Save the picture as a .png file.")
        reference = None
        if args.get("reference"):
            reference = inside(roots, args["reference"])
            if not reference.is_file():
                raise ToolError(f"{args['reference']} is not a file in the workspace.")
        try:
            strength = float(args.get("strength", DEFAULT_STRENGTH))
        except (TypeError, ValueError):
            strength = DEFAULT_STRENGTH
        try:
            files = image_files(settings.image_model, settings.model_path)
        except ImageError as e:
            raise ToolError(str(e)) from e
        sd = find_sd_cli(settings.sd_cli_path)
        if sd is None:
            raise ToolError("sd-cli is not installed, so no pictures can be made. DEPENDENCIES.md says how "
                            "to build it (scripts/install-sd-cpp.sh).")
        command = build_command(sd, files, prompt, output, shape=args.get("shape") or "square",
                                reference=reference, strength=strength)
        self.app.call_from_thread(self._note, "Making the picture. The chat model is unloaded while it works, "
                                  "then it loads again.")
        self.app.stop_chat_server()
        try:
            generate(command, output, cancelled=self._stop_reply.is_set)
        except ImageError as e:
            raise ToolError(str(e)) from e
        finally:
            self._load_blocking(self.which)
        return f"Saved {file}."

    def agent_reply(self, widget: Static) -> None:
        server = self.app.chat_server
        workspace = Path(self.query_one("#workspace", Input).value.strip() or ".").expanduser()
        if not workspace.is_dir():
            self.app.call_from_thread(self._finish_agent, widget, f"The folder {workspace} does not exist.")
            return
        roots = [workspace.resolve()] + [d for d in self.extra_dirs if d != workspace.resolve()]
        if not self.history or self.history[0].get("role") != "system":
            self.history.insert(0, {"role": "system", "content": SYSTEM_PROMPT.format(workspace=roots[0])})
        try:
            final = run_agent_turn(
                LiveServer(self.app), self.history, roots, self._ask,
                lambda line: self.app.call_from_thread(self._note, line),
                self.permissions, cancelled=self._stop_reply.is_set,
                image_maker=self._image_maker(),
            )
        except ChatError as e:
            final = f"Error: {e}"
        self.app.call_from_thread(self._finish_agent, widget, final)

    # ---- /overclock: the higher model plans, the base model carries the plan out ----

    def cmd_overclock(self, arg: str) -> None:
        if not arg:
            self._note("Use /overclock <task>, or type the task and press Overclock. The higher model plans it "
                       "(read only), you approve the plan, then the base model carries it out.")
            return
        if not self.app.settings.higher_model:
            self._note("Overclock needs a higher model. Set one in Custom build.")
            return
        if not self._agent_on():
            self._note("Overclock works in agent mode. Tick Agent first.")
            return
        if self.busy:
            return
        self.busy = True
        self._stop_reply.clear()
        self.query_one("#prompt", Input).disabled = True
        self.query_one("#stop", Button).disabled = False
        self.add_message("You", f"/overclock {arg}")
        reply = self.add_message("Model", "Overclock: starting...")
        self.overclock_reply(arg, reply)

    def _use_model(self, which: str) -> None:
        self.which = which
        self.query_one("#switch", Button).label = "Use base model" if which == "higher" else "Use higher model"

    def _load_blocking(self, which: str) -> None:
        """Load a model from the worker thread and wait until it is ready. Raises ChatError."""
        ref = self.app.settings.higher_model if which == "higher" else self.app.settings.base_model
        binary = find_llama_server()
        if binary is None:
            raise ChatError("llama-server not found. llama.cpp is a prerequisite: build it, then try again.")
        self.app.call_from_thread(self._use_model, which)
        self.app.call_from_thread(self._set_ready, False, f"Loading the {which} model: {display_name(ref)}...")
        self.app.start_chat_server(binary, chat_file(ref, self.app.settings.model_path))
        self.app.chat_server.wait_until_ready(cancelled=self._stop_reply.is_set)

    @work(thread=True, exclusive=True, group="chat-overclock")
    def overclock_reply(self, task: str, widget: Static) -> None:
        """Vega's order: compact on the fast model, the strong model plans read-only, you approve,
        then the fast model implements and stays loaded."""
        note = lambda line: self.app.call_from_thread(self._note, line)  # noqa: E731
        workspace = Path(self.query_one("#workspace", Input).value.strip() or ".").expanduser()
        if not workspace.is_dir():
            self.app.call_from_thread(self._finish_agent, widget, f"The folder {workspace} does not exist.")
            return
        roots = [workspace.resolve()] + [d for d in self.extra_dirs if d != workspace.resolve()]
        if not self.history or self.history[0].get("role") != "system":
            self.history.insert(0, {"role": "system", "content": SYSTEM_PROMPT.format(workspace=roots[0])})
        fast = self.which
        final = ""
        ready = False
        status = "Overclock did not finish. Press Load model to bring the model back."
        try:
            # 0. a long conversation is summarized on the fast model first: the strong model is slow to write
            if self.app.chat_server is not None and sum(len(m.get("content") or "") for m in self.history) > 8000:
                note("Compacting the conversation on the fast model first...")
                self._compact_now(self.app.chat_server)
            # 1. the strong model plans, read only
            note(f"Overclock: {display_name(self.app.settings.higher_model)} works out a plan. "
                 "It is slow, so it is kept short.")
            self._load_blocking("higher")
            request = OC_BRIEF + "Work out the cause and a plan for this task: " + task
            choice = "revise"
            while choice == "revise":
                self.history.append({"role": "user", "content": request})
                self.permissions.plan_mode = True
                try:
                    plan = run_agent_turn(LiveServer(self.app), self.history, roots, self._ask, note,
                                          self.permissions, cancelled=self._stop_reply.is_set,
                                          image_maker=self._image_maker())
                finally:
                    self.permissions.plan_mode = False
                if self._stop_reply.is_set():
                    choice = "stop"
                    break
                note("Plan:\n" + plan)
                choice, changes = self._ask_plan(plan, fast)
                if choice == "revise":
                    request = "Revise the plan with these changes, same format: " + changes
            if choice == "stop":
                final = "(stopped)"
                ready = True
                status = f"Stopped after the plan. Still on the {self.which} model. Use /model {fast} to go back."
            else:
                # 2. the fast model implements (or the strong one, if you chose to keep it)
                if choice == "implement":
                    note(f"Plan approved. Switching to the {fast} model to implement it.")
                    self._load_blocking(fast)
                else:
                    note("Plan approved. Implementing it on the higher model.")
                ready = True
                status = f"Implemented on the {self.which} model: {display_name(self.ref())} is ready."
                self.history.append({"role": "user", "content":
                    "The plan is approved. Implement it now, step by step, using the tools. Verify the "
                    "result before you say it works.\nTask: " + task})
                final = run_agent_turn(LiveServer(self.app), self.history, roots, self._ask, note,
                                       self.permissions, cancelled=self._stop_reply.is_set,
                                       image_maker=self._image_maker())
                note("Overclock finished.")
        except ChatError as e:
            final = f"Error: {e}"
            status = "The model is not loaded after Overclock. Press Load model to bring it back."
        self.app.call_from_thread(self._finish_agent, widget, final)
        self.app.call_from_thread(self._set_ready, ready, status)

    def _ask_plan(self, plan: str, fast: str) -> tuple[str, str]:
        """Called from the worker: shows the plan and waits for implement, revise, or stop."""
        answer = {"result": None}
        done = threading.Event()

        def got(result):
            answer["result"] = result or ("stop", "")
            done.set()

        self.app.call_from_thread(self.app.push_screen,
                                  PlanScreen(plan, fast, display_name(self.app.settings.higher_model)), got)
        while not done.wait(0.3):
            if self._closed:
                return ("stop", "")
        return answer["result"]

    def _finish_agent(self, widget: Static, final: str) -> None:
        if not self._closed:
            widget.update(f"[b]Model[/b]\n{escape(final)}")
            self._save_chat()
        self.busy = False
        self.query_one("#stop", Button).disabled = True
        prompt = self.query_one("#prompt", Input)
        prompt.disabled = False
        prompt.focus()

    def _ask(self, kind: str, description: str) -> str:
        """Called from the agent thread: shows the approval prompt and waits for the answer."""
        answer = {"choice": None}
        done = threading.Event()

        def got(choice):
            answer["choice"] = choice or "deny"
            done.set()

        self.app.call_from_thread(self.app.push_screen, ApprovalScreen(kind, description), got)
        while not done.wait(0.3):
            if self._closed or self._stop_reply.is_set():
                return "deny"
        return answer["choice"]

    def add_message(self, who: str, text: str) -> Static:
        box = self.query_one("#messages", VerticalScroll)
        widget = Static(f"[b]{who}[/b]\n{escape(text)}", classes=f"msg {who.lower()}")
        box.mount(widget)
        box.scroll_end(animate=False)
        return widget

    @work(thread=True, exclusive=True, group="chat-reply")
    def stream_reply(self, messages: list[dict], widget: Static) -> None:
        server = self.app.chat_server
        reply = ""
        try:
            for piece in server.stream_reply(messages, cancelled=self._stop_reply.is_set):
                reply += piece
                self.app.call_from_thread(widget.update, f"[b]Model[/b]\n{escape(reply)}")
        except ChatError as e:
            self.app.call_from_thread(self._set_error, str(e))
        finally:
            self.app.call_from_thread(self._finish_reply, widget, reply)

    def _set_error(self, text: str) -> None:
        if not self._closed:
            self.set_status(f"Error: {text}")

    def _finish_reply(self, widget: Static, reply: str) -> None:
        if self._closed:
            return
        if reply:
            self.history.append({"role": "assistant", "content": reply})
        else:
            widget.update("[b]Model[/b]\n(no reply)")
        self._save_chat()
        self.busy = False
        self.query_one("#stop", Button).disabled = True
        prompt = self.query_one("#prompt", Input)
        prompt.disabled = False
        prompt.focus()

    # ---- saved conversations ----

    def _clear_view(self) -> None:
        self.history.clear()
        self.chat_id = None
        self.title = ""
        self.created = None
        self.query_one("#messages", VerticalScroll).remove_children()

    def _save_chat(self) -> None:
        """Save the conversation to disk. Only exchanges with a user message are kept."""
        if not convs.visible_messages(self.history):
            return
        if self.chat_id is None:
            self.chat_id = convs.new_id()
            first = next(m["content"] for m in self.history if m["role"] == "user")
            self.title = convs.title_from(first)
            self.created = datetime.now().isoformat(timespec="seconds")
        try:
            workspace = self.query_one("#workspace", Input).value
        except Exception:
            workspace = os.getcwd()
        convs.save({
            "id": self.chat_id, "title": self.title, "created": self.created,
            "which": self.which, "ref": self.ref(), "history": self.history,
            "workspace": workspace, "extra_dirs": [str(d) for d in self.extra_dirs],
            "agent": self._agent_on(),
        })

    def _agent_on(self) -> bool:
        try:
            return self.query_one("#agent-on", Checkbox).value
        except Exception:
            return False

    def _restore(self, conv: dict) -> None:
        """Show a saved conversation: its messages, model, agent setting and folders."""
        self._clear_view()
        self.chat_id = conv["id"]
        self.title = conv.get("title", "")
        self.created = conv.get("created")
        self.history = list(conv.get("history", []))
        self.extra_dirs = [Path(d) for d in conv.get("extra_dirs", [])]
        self.which = conv.get("which") if conv.get("which") in ("base", "higher") else "base"
        if self.which == "higher" and not self.app.settings.higher_model:
            self.which = "base"
        self.query_one("#switch", Button).label = "Use base model" if self.which == "higher" else "Use higher model"
        self.query_one("#agent-on", Checkbox).value = bool(conv.get("agent"))
        self.query_one("#workspace", Input).value = conv.get("workspace") or os.getcwd()
        for m in convs.visible_messages(self.history):
            self.add_message("You" if m["role"] == "user" else "Model", m["content"])

    @on(Button.Pressed, "#overclock")
    def overclock_button(self) -> None:
        task = self.query_one("#prompt", Input).value.strip()
        if not task:
            self._note("Type the task in the message box, then press Overclock.")
            return
        self.query_one("#prompt", Input).value = ""
        self.cmd_overclock(task)

    @on(Button.Pressed, "#history")
    def show_history(self) -> None:
        self.cmd_history("")

    def cmd_history(self, arg: str) -> None:
        if self.busy:
            self._note("Wait for the reply to finish, or press Stop, then open the history.")
            return
        self.app.push_screen(ConversationsScreen(), self._open_saved)

    def _open_saved(self, conversation_id: str | None) -> None:
        if not conversation_id:
            return
        conv = convs.load(conversation_id)
        if conv is None:
            self._note("That conversation could not be read. It may have been deleted.")
            return
        self._save_chat()
        self._restore(conv)
        self._note(f"Opened \"{conv.get('title') or 'conversation'}\".")
        ref = self.ref()
        if ref is None or not is_ready(ref, False, self.app.settings.model_path):
            self._set_ready(False, "This conversation's model is not downloaded. Download it, then open again.")
            return
        target = chat_file(ref, self.app.settings.model_path)
        loaded = self.app.chat_server
        if loaded is not None and Path(loaded.model_file) == target:
            self._set_ready(True, f"{display_name(ref)} is ready. Type a message below.")
        else:
            self._set_ready(False, f"Loading {display_name(ref)}...")
            self.start_model()

    @on(Button.Pressed, "#commands")
    def show_commands(self) -> None:
        self.app.push_screen(CommandsScreen())

    @on(Button.Pressed, "#stop")
    def stop_reply(self) -> None:
        self._stop_reply.set()
        if isinstance(self.app.screen, PlanScreen):
            self.app.screen.dismiss(("stop", ""))

    @on(Button.Pressed, "#reset")
    def new_chat(self) -> None:
        self._save_chat()
        self._clear_view()

    @on(Button.Pressed, "#switch")
    def switch_model(self) -> None:
        if self.busy:
            return
        # Same conversation: the other model reads the whole history and carries on.
        self.which = "higher" if self.which == "base" else "base"
        self.query_one("#switch", Button).label = "Use base model" if self.which == "higher" else "Use higher model"
        self.add_message("Note", f"Switching to the {self.which} model. The conversation continues.")
        # Disable the message box now, before the old model is stopped, so nothing is sent to it.
        self._set_ready(False, f"Loading the {self.which} model...")
        self.start_model()

    @on(Button.Pressed, "#unload")
    def unload(self) -> None:
        if self.busy:
            return
        if self.app.chat_server is not None:
            self.app.stop_chat_server()
            self._set_ready(False, "Model unloaded. Press Load model to bring it back.")
        else:
            self.start_model()


# Typed commands: name -> handler. ALWAYS_ALLOWED can run while a reply is still being written.
TYPED_COMMANDS = {
    "help": ChatScreen.cmd_help, "clear": ChatScreen.cmd_clear, "retry": ChatScreen.cmd_retry,
    "model": ChatScreen.cmd_model, "status": ChatScreen.cmd_status, "export": ChatScreen.cmd_export,
    "copy": ChatScreen.cmd_copy, "compact": ChatScreen.cmd_compact, "undo": ChatScreen.cmd_undo,
    "plan": ChatScreen.cmd_plan, "permissions": ChatScreen.cmd_permissions,
    "add-dir": ChatScreen.cmd_add_dir, "doctor": ChatScreen.cmd_doctor, "config": ChatScreen.cmd_config,
    "history": ChatScreen.cmd_history, "overclock": ChatScreen.cmd_overclock,
}
ALWAYS_ALLOWED = {"help", "status", "copy", "permissions", "plan", "doctor", "config", "export", "add-dir"}


class DentApp(App):
    CSS_PATH = "app.tcss"
    TITLE = "Dent"
    BINDINGS = [("q", "quit", "Quit")]

    def __init__(self, settings_path: Path = settings_mod.CONFIG_PATH, open_chat: bool = False) -> None:
        super().__init__()
        self._settings_path = settings_path
        self.settings = settings_mod.load(settings_path)
        self.chat_server: ChatServer | None = None
        self._open_chat = open_chat

    def start_chat_server(self, binary: Path, model_file: Path) -> None:
        self.stop_chat_server()
        self.chat_server = ChatServer(binary, model_file)

    def stop_chat_server(self) -> None:
        if self.chat_server is not None:
            self.chat_server.stop()
            self.chat_server = None

    def on_unmount(self) -> None:
        self.stop_chat_server()

    def save_settings(self) -> None:
        settings_mod.save(self.settings, self._settings_path)

    def start_measurement(self) -> None:
        self.run_measurement()

    @work(thread=True, exclusive=True, group="measure")
    def run_measurement(self) -> None:
        copy_gbps = measure_copy_gbps()
        fingerprint = detect(self.settings.model_path).fingerprint
        self.call_from_thread(self._store_measurement, copy_gbps, fingerprint)

    def start_speed_tests(self) -> None:
        self.run_speed_tests()

    @work(thread=True, exclusive=True, group="bench")
    def run_speed_tests(self) -> None:
        from .catalog import chat_model
        from .download import destination
        from .refs import catalog_files, kind_of, location_of

        s = self.settings
        binary = find_llama_bench(s.llama_bench_path)
        if binary is None:
            self._broadcast_bench("llama-bench not found. Put its path in the box above, then measure again.", busy=False)
            return
        refs = [r for r in (s.base_model, s.higher_model) if r and kind_of(r) == "catalog"]
        if not refs:
            self._broadcast_bench("Pick a configuration with downloaded catalog models first.", busy=False)
            return
        fingerprint = detect(s.model_path).fingerprint
        for number, ref in enumerate(refs, start=1):
            key = location_of(ref)
            files = catalog_files(ref, s.model_path, image=False)
            if not files or not files[0].present:
                self._broadcast_bench(f"{chat_model(key).name}: not downloaded yet, skipped.")
                continue
            dest = destination(s.model_path, files[0].file, "chat")
            self._broadcast_bench(
                f"Timing {chat_model(key).name} ({number} of {len(refs)}). This can take a few minutes; "
                "the bar keeps moving while it runs."
            )
            try:
                tok_s = benchmark(binary, dest)
            except BenchmarkError as e:
                self._broadcast_bench(f"{chat_model(key).name}: could not run here ({e}).")
                continue
            self.call_from_thread(self._store_speed, fingerprint, key, tok_s)
            self._broadcast_bench(f"{chat_model(key).name}: {tok_s:.1f} tok/s measured.")
        self._broadcast_bench(f"Speed test finished.\nllama-bench: {binary}", busy=False)

    def _store_speed(self, fingerprint: str, key: str, tok_s: float) -> None:
        self.settings.speed_tests.setdefault(fingerprint, {})[key] = tok_s
        self.save_settings()
        self._refresh_all()

    def _broadcast_bench(self, text: str, busy: bool = True) -> None:
        self.call_from_thread(self._set_bench_text, text, busy)

    def _set_bench_text(self, text: str, busy: bool) -> None:
        for screen in self.screen_stack:
            if isinstance(screen, HardwareScreen):
                screen.set_bench_status(text, busy)

    def _refresh_all(self) -> None:
        for screen in self.screen_stack:
            if isinstance(screen, (HomeScreen, HardwareScreen)):
                screen.refresh_status()

    def _store_measurement(self, copy_gbps: float, fingerprint: str) -> None:
        self.settings.ram_copy_gbps = copy_gbps
        self.settings.ram_copy_for = fingerprint
        self.save_settings()
        for screen in self.screen_stack:
            if isinstance(screen, (HomeScreen, HardwareScreen)):
                screen.refresh_status()

    def on_mount(self) -> None:
        self.push_screen(HomeScreen())
        if self._open_chat:
            self.push_screen(ChatScreen())
