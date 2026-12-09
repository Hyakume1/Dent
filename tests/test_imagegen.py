import asyncio
import json
import sys
from pathlib import Path

import pytest

from dent import imagegen, settings as settings_mod
from dent.agent import Permissions, ToolError, run_agent_turn, TOOLS
from dent.app import ChatScreen, DentApp
from dent.catalog import image_model
from dent.download import destination
from dent.imagegen import ImageError, build_command, find_sd_cli, generate, image_files, image_size

FAKE_SD = '''#!{python}
import json, pathlib, sys
args = sys.argv[1:]
out = pathlib.Path(args[args.index("-o") + 1])
pathlib.Path(str(out) + ".args.json").write_text(json.dumps(args))
if "FAIL" in args[args.index("-p") + 1]:
    print("loading the model failed: out of memory", file=sys.stderr)
    sys.exit(3)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes(b"\\x89PNG fake picture")
'''


@pytest.fixture
def fake_sd(tmp_path):
    path = tmp_path / "bin" / "sd-cli"
    path.parent.mkdir()
    path.write_text(FAKE_SD.format(python=sys.executable))
    path.chmod(0o755)
    return path


@pytest.fixture(autouse=True)
def own_log(tmp_path, monkeypatch):
    monkeypatch.setattr(imagegen, "LOG_PATH", tmp_path / "sd-cli.log")


def zimage_folder(root: Path) -> Path:
    folder = root / "zimage"
    folder.mkdir(parents=True)
    for name in ("z-image-turbo-Q5_K_S.gguf", "Qwen3-4B-Q5_K_M.gguf", "ae.safetensors"):
        (folder / name).write_bytes(b"x")
    return folder


def test_find_sd_cli_prefers_the_configured_path_then_path_then_build_folders(tmp_path, monkeypatch):
    home = tmp_path / "home"
    built = home / "stable-diffusion.cpp" / "build" / "bin" / "sd-cli"
    built.parent.mkdir(parents=True)
    built.write_text("")
    monkeypatch.setattr(imagegen.shutil, "which", lambda name: None)
    assert find_sd_cli(None, home=home) == built
    typed = tmp_path / "mine" / "sd-cli"
    typed.parent.mkdir()
    typed.write_text("")
    assert find_sd_cli(str(typed), home=home) == typed
    assert find_sd_cli(str(tmp_path / "gone"), home=tmp_path / "nothing") is None


def test_a_zimage_folder_is_found_by_its_file_names(tmp_path):
    files = image_files(f"path:{zimage_folder(tmp_path)}", tmp_path)
    assert files.family == "Z-Image"
    assert files.diffusion.name == "z-image-turbo-Q5_K_S.gguf"
    assert files.llm.name == "Qwen3-4B-Q5_K_M.gguf" and files.vae.name == "ae.safetensors"


def test_an_incomplete_folder_says_what_it_is_missing(tmp_path):
    folder = tmp_path / "half"
    folder.mkdir()
    (folder / "ae.safetensors").write_bytes(b"x")
    with pytest.raises(ImageError, match="incomplete"):
        image_files(f"path:{folder}", tmp_path)


def test_a_single_checkpoint_file_is_a_checkpoint(tmp_path):
    ckpt = tmp_path / "dreamshaper.safetensors"
    ckpt.write_bytes(b"x")
    files = image_files(f"path:{ckpt}", tmp_path)
    assert files.family == "checkpoint" and files.checkpoint == ckpt and files.steps == 20


def test_a_downloaded_catalog_model_is_found_in_the_image_folder(tmp_path):
    model = image_model("zimage-turbo-q4")
    for file in model.files:
        dest = destination(tmp_path, file, "image")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x")
    files = image_files("catalog:zimage-turbo-q4", tmp_path)
    assert files.family == "Z-Image" and files.steps == 8


def test_a_catalog_model_not_yet_downloaded_says_so(tmp_path):
    with pytest.raises(ImageError, match="not downloaded"):
        image_files("catalog:zimage-turbo-q4", tmp_path)


def test_the_zimage_command_keeps_the_text_encoder_on_the_cpu(tmp_path, fake_sd):
    files = image_files(f"path:{zimage_folder(tmp_path)}", tmp_path)
    cmd = build_command(fake_sd, files, "a lighthouse", tmp_path / "out.png", shape="portrait", seed=7)
    assert "--backend" in cmd and cmd[cmd.index("--backend") + 1] == "te=cpu"
    assert cmd[cmd.index("-W") + 1] == "832" and cmd[cmd.index("-H") + 1] == "1216"
    assert cmd[cmd.index("--steps") + 1] == "8" and cmd[cmd.index("--seed") + 1] == "7"
    assert "-i" not in cmd


def test_a_reference_adds_img2img_with_the_strength(tmp_path, fake_sd):
    files = image_files(f"path:{zimage_folder(tmp_path)}", tmp_path)
    ref = tmp_path / "ref.png"
    cmd = build_command(fake_sd, files, "same style", tmp_path / "o.png", reference=ref, strength=0.4)
    assert cmd[cmd.index("-i") + 1] == str(ref)
    assert cmd[cmd.index("--strength") + 1] == "0.40"


def test_strength_is_kept_in_a_safe_range(tmp_path, fake_sd):
    files = image_files(f"path:{zimage_folder(tmp_path)}", tmp_path)
    cmd = build_command(fake_sd, files, "x", tmp_path / "o.png", reference=tmp_path / "r.png", strength=5)
    assert cmd[cmd.index("--strength") + 1] == "0.95"


def test_sd15_sizes_are_native_and_sdxl_is_large(tmp_path):
    ckpt = tmp_path / "v1-5.safetensors"
    ckpt.write_bytes(b"x")
    small = image_files(f"path:{ckpt}", tmp_path)
    assert image_size(small, "square") == (512, 512)
    assert image_size(small, "portrait") == (512, 768)
    xl_file = tmp_path / "sd_xl_base_1.0.safetensors"
    xl_file.write_bytes(b"x")
    assert image_size(image_files(f"path:{xl_file}", tmp_path), "square") == (1024, 1024)


def test_generate_writes_the_picture(tmp_path, fake_sd):
    files = image_files(f"path:{zimage_folder(tmp_path)}", tmp_path)
    out = tmp_path / "images" / "a.png"
    generate(build_command(fake_sd, files, "a cat", out), out)
    assert out.read_bytes().startswith(b"\x89PNG")


def test_a_failing_sd_cli_gives_the_reason_and_the_log(tmp_path, fake_sd):
    files = image_files(f"path:{zimage_folder(tmp_path)}", tmp_path)
    out = tmp_path / "a.png"
    with pytest.raises(ImageError, match="out of memory") as err:
        generate(build_command(fake_sd, files, "FAIL please", out), out)
    assert "sd-cli.log" in str(err.value)
    assert not out.exists()


def test_a_stop_request_kills_sd_cli(tmp_path):
    slow = tmp_path / "slow-sd"
    slow.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
    slow.chmod(0o755)
    with pytest.raises(ImageError, match="Stopped"):
        generate([str(slow)], tmp_path / "a.png", cancelled=lambda: True)


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)
        self.tools_seen = []

    def complete(self, messages, tools=None):
        self.tools_seen.append([t["function"]["name"] for t in tools or []])
        return self.replies.pop(0)


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def text(t):
    return {"role": "assistant", "content": t}


def turn(replies, ask_answer="once", plan=False, image_maker=None, tmp_path=None):
    server = Scripted(replies)
    made = []
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "make it"}]
    permissions = Permissions()
    permissions.plan_mode = plan

    def maker(args, roots):
        made.append(args)
        if image_maker:
            return image_maker(args, roots)
        return f"Saved {args['file']}."

    final = run_agent_turn(server, messages, [tmp_path or Path(".")], lambda kind, desc: ask_answer,
                           lambda line: None, permissions, image_maker=maker)
    return final, made, messages, server


def test_make_image_runs_after_approval(tmp_path):
    final, made, messages, server = turn([call("make_image", prompt="a fox", file="fox.png"), text("Done.")],
                                         tmp_path=tmp_path)
    assert made == [{"prompt": "a fox", "file": "fox.png"}]
    assert any(m.get("content") == "Saved fox.png." for m in messages if m["role"] == "tool")
    assert "make_image" in server.tools_seen[0]


def test_make_image_does_not_run_when_refused(tmp_path):
    _, made, messages, _ = turn([call("make_image", prompt="a fox", file="fox.png"), text("ok")],
                                ask_answer="deny", tmp_path=tmp_path)
    assert made == []
    assert any("refused" in (m.get("content") or "") for m in messages if m["role"] == "tool")


def test_make_image_does_not_run_in_plan_mode(tmp_path):
    _, made, messages, _ = turn([call("make_image", prompt="a fox", file="fox.png"), text("ok")],
                                plan=True, tmp_path=tmp_path)
    assert made == []
    assert any("Plan mode" in (m.get("content") or "") for m in messages if m["role"] == "tool")


def test_without_an_image_model_the_tool_is_not_offered(tmp_path):
    server = Scripted([text("no pictures here")])
    run_agent_turn(server, [{"role": "user", "content": "hi"}], [tmp_path], lambda k, d: "once",
                   lambda line: None, Permissions())
    assert "make_image" not in server.tools_seen[0]
    assert "make_image" not in [t["function"]["name"] for t in TOOLS]


def test_a_tool_error_from_the_picture_goes_back_to_the_model(tmp_path):
    def broken(args, roots):
        raise ToolError("sd-cli is not installed")
    _, _, messages, _ = turn([call("make_image", prompt="a fox", file="fox.png"), text("I could not.")],
                             image_maker=broken, tmp_path=tmp_path)
    assert any(m.get("content") == "error: sd-cli is not installed" for m in messages if m["role"] == "tool")


def setup_app(tmp_path, monkeypatch, image_ref, sd_path):
    settings_path = tmp_path / "settings.json"
    settings_mod.save(settings_mod.Settings(model_dir=str(tmp_path / "models"), base_model="path:/x/fast.gguf",
                                            image_model=image_ref, sd_cli_path=str(sd_path)), settings_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    events = []

    class Fake:
        def complete(self, messages, tools=None):
            raise AssertionError("not used")

        def stop(self):
            events.append("stop")

    def fake_load(self, which):
        events.append(("load", which))
        self.app.chat_server = Fake()

    monkeypatch.setattr(ChatScreen, "_load_blocking", fake_load)
    return settings_path, ws, events


def test_the_chat_model_is_unloaded_for_the_picture_and_loaded_again(tmp_path, monkeypatch, fake_sd):
    settings_path, ws, events = setup_app(tmp_path, monkeypatch, f"path:{zimage_folder(tmp_path)}", fake_sd)

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            app.chat_server = type("S", (), {"stop": lambda self: events.append("stop"),
                                             "complete": lambda self, m, t=None: None})()
            result = await asyncio.to_thread(scr._make_image, {"prompt": "a fox", "file": "images/fox.png"}, [ws])
            assert result == "Saved images/fox.png."

    asyncio.run(run())
    assert (ws / "images" / "fox.png").read_bytes().startswith(b"\x89PNG")
    # the trailing "stop" is the app shutting down, which stops the reloaded server
    assert events[:2] == ["stop", ("load", "base")]


def test_the_chat_model_comes_back_even_when_the_picture_fails(tmp_path, monkeypatch, fake_sd):
    settings_path, ws, events = setup_app(tmp_path, monkeypatch, f"path:{zimage_folder(tmp_path)}", fake_sd)

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            app.chat_server = type("S", (), {"stop": lambda self: events.append("stop"),
                                             "complete": lambda self, m, t=None: None})()
            with pytest.raises(ToolError, match="out of memory"):
                await asyncio.to_thread(scr._make_image, {"prompt": "FAIL", "file": "a.png"}, [ws])

    asyncio.run(run())
    assert events[:2] == ["stop", ("load", "base")]


def test_a_reference_outside_the_workspace_is_refused(tmp_path, monkeypatch, fake_sd):
    settings_path, ws, events = setup_app(tmp_path, monkeypatch, f"path:{zimage_folder(tmp_path)}", fake_sd)
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"x")

    async def run():
        app = DentApp(settings_path=settings_path, open_chat=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            scr = app.screen
            with pytest.raises(ToolError):
                await asyncio.to_thread(scr._make_image,
                                        {"prompt": "x", "file": "a.png", "reference": str(outside)}, [ws])

    asyncio.run(run())
    assert events == []  # nothing was unloaded


def kontext_folder(root: Path) -> Path:
    folder = root / "kontext"
    folder.mkdir(parents=True)
    for name in ("flux1-kontext-dev-Q4_K_S.gguf", "clip_l.safetensors", "t5xxl_fp8_e4m3fn.safetensors", "ae.safetensors"):
        (folder / name).write_bytes(b"x")
    return folder


def klein_folder(root: Path) -> Path:
    folder = root / "klein"
    folder.mkdir(parents=True)
    for name in ("flux-2-klein-9b-Q5_K_S.gguf", "Qwen3-8B-Q4_K_M.gguf", "flux2-vae.safetensors"):
        (folder / name).write_bytes(b"x")
    return folder


def test_a_kontext_folder_is_recognised_and_edits_the_reference(tmp_path, fake_sd):
    files = image_files(f"path:{kontext_folder(tmp_path)}", tmp_path)
    assert files.family == "FLUX Kontext" and files.steps == 28 and files.guidance == 1.5
    ref = tmp_path / "fox.png"
    cmd = build_command(fake_sd, files, "put it at night", tmp_path / "o.png", reference=ref, strength=0.3)
    assert cmd[cmd.index("-r") + 1] == str(ref)
    assert "-i" not in cmd and "--strength" not in cmd
    assert cmd[cmd.index("--guidance") + 1] == "1.5"
    assert cmd[cmd.index("--backend") + 1] == "te=cpu" and "--clip_l" in cmd


def test_a_klein_folder_is_recognised_and_edits_the_reference(tmp_path, fake_sd):
    files = image_files(f"path:{klein_folder(tmp_path)}", tmp_path)
    assert files.family == "FLUX.2 klein" and files.steps == 8
    cmd = build_command(fake_sd, files, "winter", tmp_path / "o.png", reference=tmp_path / "f.png")
    assert "-r" in cmd and "--llm" in cmd and "--guidance" not in cmd
    assert "--clip_l" not in cmd


def test_klein_without_a_reference_is_plain_text_to_image(tmp_path, fake_sd):
    cmd = build_command(fake_sd, image_files(f"path:{klein_folder(tmp_path)}", tmp_path), "a boat", tmp_path / "o.png")
    assert "-r" not in cmd and "-i" not in cmd


def test_downloaded_kontext_and_klein_are_found_by_their_files(tmp_path):
    for key in ("kontext-q4", "klein-q5"):
        for file in image_model(key).files:
            dest = destination(tmp_path, file, "image")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"x")
    assert image_files("catalog:kontext-q4", tmp_path).family == "FLUX Kontext"
    assert image_files("catalog:klein-q5", tmp_path).family == "FLUX.2 klein"


def test_the_refs_checks_accept_both_folders(tmp_path):
    from dent.refs import check_image_path
    assert check_image_path(str(kontext_folder(tmp_path))) is None
    assert check_image_path(str(klein_folder(tmp_path))) is None
