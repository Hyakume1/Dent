from dent.catalog import CHAT_MODELS, IMAGE_MODELS, chat_model, image_model
from dent.hardware import GpuInfo, Hardware
from dent.recommend import BASE_MIN_TOKENS, HIGHER_MARGIN, HIGHER_MIN_TOKENS, chat_fit, image_fit, recommend
from dent.speed import estimate_tokens_per_second


def hw(ram: float, vram: float | None = None, unified: bool = False) -> Hardware:
    gpu = GpuInfo("Test GPU", vram, unified=unified) if vram is not None else None
    return Hardware("Test CPU", 8, ram, gpu, 200.0)


def nvidia(ram: float, vram: float) -> Hardware:
    return Hardware("Test CPU", 8, ram, GpuInfo("NVIDIA GeForce RTX 4070", vram), 200.0)


def test_owner_machine_gets_the_owners_own_pair():
    # RTX 4070 12 GiB, 31 GiB RAM: the setup the owner runs by hand.
    rec = recommend(nvidia(ram=31.3, vram=12))
    assert rec.base.key == "qwen36-35b-a3b-ud-q4"
    assert rec.higher.key == "qwen38-27b-q4"
    assert rec.image.key == "klein-q5"  # the one image model, it fits 12 GiB
    assert rec.base_tokens_per_second >= BASE_MIN_TOKENS
    assert HIGHER_MIN_TOKENS <= rec.higher_tokens_per_second < BASE_MIN_TOKENS


def test_higher_is_clearly_stronger_than_base_whenever_present():
    machines = [
        nvidia(ram=31.3, vram=12),
        nvidia(ram=16, vram=8),
        nvidia(ram=16, vram=6),
        nvidia(ram=64, vram=24),
        hw(ram=16),
        hw(ram=8),
        hw(ram=4),
        hw(ram=16, vram=11.2, unified=True),
    ]
    for machine in machines:
        rec = recommend(machine)
        if rec.base and rec.higher:
            assert rec.higher.strength >= rec.base.strength + HIGHER_MARGIN
            assert rec.higher_tokens_per_second >= HIGHER_MIN_TOKENS


def test_base_is_fast_on_every_machine_that_can_run_one():
    for machine in [nvidia(ram=31.3, vram=12), nvidia(ram=16, vram=8), hw(ram=16), hw(ram=4)]:
        rec = recommend(machine)
        assert rec.base is not None
        assert rec.base_tokens_per_second >= BASE_MIN_TOKENS


def test_no_gpu_leaves_image_generation_off_and_says_it_is_optional():
    rec = recommend(hw(ram=16))
    assert rec.image is None
    assert any("optional" in n for n in rec.notes)


def test_low_ram_no_gpu_gets_a_small_model():
    rec = recommend(hw(ram=4))
    assert rec.base is not None and rec.base.key == "qwen35-0.8b-q4"
    assert rec.higher is not None and rec.higher.key == "qwen35-2b-q4"


def test_tiny_machine_gets_a_note_not_a_crash():
    rec = recommend(hw(ram=1))
    assert rec.base is None and rec.higher is None
    assert any("Not even the smallest" in n for n in rec.notes)


def test_apple_unified_memory_counts_as_gpu_memory():
    rec = recommend(hw(ram=16, vram=11.2, unified=True))
    assert rec.base is not None
    assert chat_fit(rec.base, hw(ram=16, vram=11.2, unified=True)).usable


def test_image_model_is_chosen_by_gpu_memory():
    from dent.recommend import best_image_model
    for vram in (10, 12, 16, 24):
        assert best_image_model(nvidia(ram=32, vram=vram)).key == "klein-q5", vram
    for vram in (8, 9.9):
        assert best_image_model(nvidia(ram=32, vram=vram)).key == "klein-q4", vram
    assert best_image_model(nvidia(ram=32, vram=7.9)) is None
    assert best_image_model(hw(ram=32)) is None  # no GPU: optional and off


def test_image_fit_thresholds():
    assert image_fit(image_model("klein-q5"), hw(ram=32, vram=9.9)).level == "no"
    assert image_fit(image_model("klein-q5"), hw(ram=32, vram=10)).level == "gpu"
    assert image_fit(image_model("klein-q5"), hw(ram=32)).level == "no"


def test_manual_override_replaces_detected_vram():
    detected = nvidia(ram=32, vram=8)
    typed = detected.with_override(16)
    assert typed.vram_gib == 16
    assert typed.gpu_is_manual
    assert recommend(typed).image.key == "klein-q5"      # 16 GiB: enough for the image model
    assert recommend(detected).image is None             # 8 GiB: too little, so no image model


def test_every_catalog_entry_has_a_url_and_positive_size():
    for m in CHAT_MODELS:
        assert m.file.url.startswith("https://huggingface.co/")
        assert m.size_bytes > 0
        assert 0 < m.active_fraction <= 1
    for m in IMAGE_MODELS:
        assert all(f.size_bytes > 0 for f in m.files)


def test_catalog_covers_several_families_and_sizes():
    families = {m.family for m in CHAT_MODELS}
    assert {"Qwen", "Gemma", "Llama", "Mistral", "Phi", "DeepSeek"} <= families
    sizes = sorted(m.size_bytes for m in CHAT_MODELS)
    assert sizes[0] < 1 * 2**30 and sizes[-1] > 35 * 2**30


def test_speed_estimate_matches_owner_measurements():
    from dent.bandwidth import OWNER_COPY_GBPS
    owner = nvidia(ram=31.3, vram=12).with_measured_ram(OWNER_COPY_GBPS)
    # Measured on the owner's box: about 47 tokens/s for the 35B-A3B, about 5 for the 27B dense.
    assert 40 <= estimate_tokens_per_second(chat_model("qwen36-35b-a3b-ud-q4"), owner) <= 65
    assert 4 <= estimate_tokens_per_second(chat_model("qwen38-27b-q4"), owner) <= 8


def test_speed_drops_as_more_of_the_model_sits_in_ram():
    big = nvidia(ram=64, vram=24)
    small = nvidia(ram=64, vram=6)
    m = chat_model("qwen38-27b-q4")
    assert estimate_tokens_per_second(m, big) > estimate_tokens_per_second(m, small)
