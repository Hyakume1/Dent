from dent.hardware import GpuInfo, Hardware
from dent.recommend import chat_fit, image_fit, recommend
from dent.catalog import CHAT_MODELS, IMAGE_MODELS, chat_model, image_model


def hw(ram: float, vram: float | None = None, unified: bool = False) -> Hardware:
    gpu = GpuInfo("Test GPU", vram, unified=unified) if vram is not None else None
    return Hardware("Test CPU", 8, ram, gpu, 200.0)


def keys(rec):
    return (
        rec.base.key if rec.base else None,
        rec.higher.key if rec.higher else None,
        rec.image.key if rec.image else None,
    )


def test_owner_machine_gets_big_models():
    # RTX 4070 12 GiB, 31 GiB RAM
    rec = recommend(hw(ram=31, vram=12))
    assert keys(rec) == ("qwen35-9b-q6", "qwen36-35b-a3b-ud-q4", "zimage-turbo-q5")


def test_small_gpu_gets_small_models_and_no_image_gap():
    rec = recommend(hw(ram=16, vram=6))
    assert rec.base is not None and rec.base.key == "qwen35-4b-q4"
    assert rec.image is not None and rec.image.key == "zimage-turbo-q4"


def test_no_gpu_gets_cpu_models_and_skips_images():
    rec = recommend(hw(ram=16))
    assert rec.base is not None
    assert rec.image is None
    assert any("Image generation is skipped" in n for n in rec.notes)
    assert all(chat_fit(m, hw(ram=16)).level in ("cpu", "no") for m in (rec.base, rec.higher) if m)


def test_low_ram_no_gpu_still_gets_something_small():
    rec = recommend(hw(ram=4))
    # 60% of 4 GiB is 2.4 GiB: the 2B (1.2 GiB + overhead) runs, the 4B does not.
    assert rec.base is not None and rec.base.key == "qwen35-2b-q4"
    assert rec.higher is None


def test_tiny_machine_gets_a_note_not_a_crash():
    rec = recommend(hw(ram=1))
    assert rec.base is None
    assert any("Not even the smallest" in n for n in rec.notes)


def test_higher_is_never_smaller_than_base():
    for ram, vram in [(8, 4), (16, 8), (32, 12), (64, 24), (128, 80)]:
        rec = recommend(hw(ram=ram, vram=vram))
        if rec.base and rec.higher:
            assert rec.higher.size_bytes > rec.base.size_bytes, (ram, vram)


def test_apple_unified_memory_counts_as_gpu_memory():
    # 16 GiB unified memory -> about 11 GiB usable as GPU memory
    rec = recommend(hw(ram=16, vram=11.2, unified=True))
    assert rec.base is not None and chat_fit(rec.base, hw(ram=16, vram=11.2, unified=True)).level == "gpu"


def test_image_fit_thresholds():
    assert image_fit(image_model("zimage-turbo-q5"), hw(ram=32, vram=9.9)).level == "no"
    assert image_fit(image_model("zimage-turbo-q5"), hw(ram=32, vram=10)).level == "gpu"
    assert image_fit(image_model("zimage-turbo-q4"), hw(ram=32)).level == "no"


def test_every_catalog_entry_has_a_url_and_positive_size():
    for m in CHAT_MODELS:
        assert m.file.url.startswith("https://huggingface.co/")
        assert m.size_bytes > 0
    for m in IMAGE_MODELS:
        assert all(f.size_bytes > 0 for f in m.files)
        assert m.size_bytes > 0


def test_manual_override_replaces_detected_vram():
    detected = hw(ram=32, vram=8)
    typed = detected.with_override(16)
    assert typed.vram_gib == 16
    assert typed.gpu_is_manual
    assert recommend(typed).image.key == "zimage-turbo-q5"
    assert recommend(detected).image.key == "zimage-turbo-q4"
