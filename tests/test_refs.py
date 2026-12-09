from dent.refs import check_chat_path, check_image_path, is_ready, path_ref, kind_of, location_of, display_name


def test_chat_path_must_be_an_existing_gguf(tmp_path):
    assert "No file" in check_chat_path(str(tmp_path / "missing.gguf"))
    assert "is a folder" in check_chat_path(str(tmp_path))
    text = tmp_path / "notes.txt"
    text.write_text("x")
    assert "not a .gguf" in check_chat_path(str(text))
    model = tmp_path / "model.gguf"
    model.write_bytes(b"x")
    assert check_chat_path(str(model)) is None


def test_image_folder_needs_a_complete_family(tmp_path):
    assert "No file or folder" in check_image_path(str(tmp_path / "nope"))
    (tmp_path / "z-image-turbo-Q5_K_S.gguf").write_bytes(b"x")
    assert "missing image model files" in check_image_path(str(tmp_path))
    (tmp_path / "Qwen3-4B-Q5_K_M.gguf").write_bytes(b"x")
    (tmp_path / "ae.safetensors").write_bytes(b"x")
    assert check_image_path(str(tmp_path)) is None


def test_flux_folder_is_accepted(tmp_path):
    for name in ("flux1-schnell-Q4_K_S.gguf", "clip_l.safetensors", "t5xxl_fp8_e4m3fn.safetensors", "ae.safetensors"):
        (tmp_path / name).write_bytes(b"x")
    assert check_image_path(str(tmp_path)) is None


def test_single_checkpoint_file_is_accepted(tmp_path):
    checkpoint = tmp_path / "v1-5-pruned-emaonly.safetensors"
    checkpoint.write_bytes(b"x")
    assert check_image_path(str(checkpoint)) is None
    notes = tmp_path / "notes.txt"
    notes.write_text("x")
    assert "not a model checkpoint" in check_image_path(str(notes))


def test_refs_round_trip():
    ref = path_ref("/models/a.gguf")
    assert kind_of(ref) == "path"
    assert location_of(ref) == "/models/a.gguf"
    assert display_name(ref) == "a.gguf (your file)"
    assert display_name(None) == "none"


def test_path_reference_is_ready_only_when_file_exists(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    assert is_ready(path_ref(str(model)), image=False, model_dir=tmp_path)
    assert not is_ready(path_ref(str(tmp_path / "gone.gguf")), image=False, model_dir=tmp_path)
