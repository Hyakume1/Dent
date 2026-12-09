from dent.bandwidth import GPU_TABLE_GBPS, Bandwidth, describe, gpu_lookup, measure_copy_gbps, resolve
from dent.hardware import GpuInfo, Hardware


def hw(gpu=None, ram_copy=None):
    return Hardware("CPU", 8, 16, gpu, 100, ram_copy_gbps=ram_copy)


def test_table_matches_full_card_names_and_prefers_longest_match():
    assert gpu_lookup("NVIDIA GeForce RTX 4070")[0] == 504
    assert gpu_lookup("NVIDIA GeForce RTX 4070 Ti SUPER")[0] == 672
    assert gpu_lookup("NVIDIA GeForce RTX 4070 Ti")[0] == 504
    assert gpu_lookup("NVIDIA GeForce RTX 3060 Laptop GPU")[0] == 360


def test_unknown_card_is_not_matched():
    assert gpu_lookup("Some Unknown Card 9000") is None


def test_apple_chip_names_map_to_their_bandwidth():
    assert gpu_lookup("Apple M2 Pro")[0] == 200
    assert gpu_lookup("Apple M2")[0] == 100
    assert gpu_lookup("Apple M1 Max")[0] == 400


def test_resolve_marks_guesses_and_measurements():
    unknown = resolve(hw(GpuInfo("Mystery GPU", 8.0), ram_copy=None))
    assert unknown.gpu_source == "guess"
    assert unknown.ram_source == "default"

    known = resolve(hw(GpuInfo("NVIDIA GeForce RTX 4070", 12.0), ram_copy=17.7))
    assert known.gpu_source == "table" and known.gpu_gbps == 504
    assert known.ram_source == "measured"
    assert 34 <= known.ram_gbps <= 36  # the owner's calibration point


def test_no_gpu_resolves_without_gpu_speed():
    bw = resolve(hw(None))
    assert bw.gpu_source == "none"


def test_describe_says_where_each_number_came_from():
    lines = describe(Bandwidth(504, "table", "rtx 4070", 35.0, "measured"))
    assert "published spec" in lines[0] and "measured" in lines[1]
    guess = describe(Bandwidth(300, "guess", "Mystery", 20.0, "default"))
    assert "guess" in guess[0] and "not measured" in guess[1]


def test_copy_measurement_returns_a_positive_speed():
    assert measure_copy_gbps(size_mib=16, repeats=2) > 0
