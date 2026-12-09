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


def test_image_folder_needs_the_klein_files(tmp_path):
    assert "No folder" in check_image_path(str(tmp_path / "nope"))
    (tmp_path / "flux-2-klein-9b-Q5_K_S.gguf").write_bytes(b"x")
    assert "missing FLUX.2 klein files" in check_image_path(str(tmp_path))
    (tmp_path / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"x")
    (tmp_path / "flux2-vae.safetensors").write_bytes(b"x")
    assert check_image_path(str(tmp_path)) is None


def test_a_single_checkpoint_file_is_refused(tmp_path):
    checkpoint = tmp_path / "v1-5-pruned-emaonly.safetensors"
    checkpoint.write_bytes(b"x")
    assert "Give the folder" in check_image_path(str(checkpoint))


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
