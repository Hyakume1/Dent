import os
import stat
import sys

import pytest

from dent.catalog import CHAT_MODELS, chat_model
from dent.hardware import GpuInfo, Hardware
from dent.runtime import BenchmarkError, benchmark, find_llama_bench
from dent.speed import calibration, estimate_tokens_per_second, speed_label


posix_only = pytest.mark.skipif(sys.platform == "win32", reason="fake binaries are POSIX shell scripts")
EXE = ".exe" if sys.platform == "win32" else ""


def fake_bench(tmp_path, body: str):
    script = tmp_path / "llama-bench"
    script.write_text("#!/bin/sh\n" + body)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


@posix_only
def test_benchmark_reads_generation_speed(tmp_path):
    json_out = '[{"n_prompt": 0, "n_gen": 64, "avg_ts": 51.25}]'
    binary = fake_bench(tmp_path, f"echo '{json_out}'\n")
    assert benchmark(binary, tmp_path / "m.gguf") == pytest.approx(51.25)


@posix_only
def test_benchmark_reports_the_last_error_line(tmp_path):
    binary = fake_bench(tmp_path, "echo 'CUDA error: out of memory' >&2\nexit 1\n")
    with pytest.raises(BenchmarkError, match="out of memory"):
        benchmark(binary, tmp_path / "m.gguf")


@posix_only
def test_benchmark_rejects_unreadable_output(tmp_path):
    binary = fake_bench(tmp_path, "echo 'not json'\n")
    with pytest.raises(BenchmarkError):
        benchmark(binary, tmp_path / "m.gguf")


@posix_only
def test_find_uses_configured_path_first(tmp_path):
    binary = fake_bench(tmp_path, "exit 0\n")
    assert find_llama_bench(str(binary)) == binary


@pytest.mark.parametrize("layout", ["bin", "bin/Release"])
def test_find_locates_a_build_in_either_layout(tmp_path, layout):
    folder = tmp_path / "llama.cpp" / "build-dent" / layout
    folder.mkdir(parents=True)
    binary = folder / f"llama-bench{EXE}"
    binary.write_text("x")
    assert find_llama_bench(home=tmp_path) == binary


def _gpu_hw(speed_tests=None):
    hw = Hardware("CPU", 16, 31.3, GpuInfo("NVIDIA GeForce RTX 4070", 12.0), 100)
    hw = hw.with_measured_ram(17.7)
    return hw.with_speed_tests(speed_tests or {})


def test_measured_speed_replaces_the_estimate():
    model = chat_model("qwen36-35b-a3b-ud-q4")
    hw = _gpu_hw({model.key: 47.0})
    assert estimate_tokens_per_second(model, hw) == 47.0
    assert "measured" in speed_label(model, hw)


def test_one_measurement_calibrates_the_other_models():
    base = _gpu_hw()
    model = chat_model("qwen38-27b-q4")
    raw = estimate_tokens_per_second(model, base)
    measured_hw = _gpu_hw({chat_model("qwen36-35b-a3b-ud-q4").key: 2 * estimate_tokens_per_second(chat_model("qwen36-35b-a3b-ud-q4"), base)})
    assert calibration(measured_hw) == pytest.approx(2.0, rel=0.01)
    assert estimate_tokens_per_second(model, measured_hw) == pytest.approx(2 * raw, rel=0.01)
    assert "est." in speed_label(model, measured_hw)


def test_calibration_is_clamped():
    base = _gpu_hw()
    model = chat_model("qwen38-27b-q4")
    absurd = _gpu_hw({chat_model("qwen36-35b-a3b-ud-q4").key: 10_000.0})
    assert calibration(absurd) <= 5.0
    assert calibration(base) == 1.0
