"""Unit tests for fair GPU benchmarking helpers, adapters, config, and CLI."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from benchmark.cli import build_parser
from benchmark.config import BenchmarkConfig, load_config
from benchmark.models.base import build_batches, resolve_dtype
from benchmark.models.conformer import NeMoFastConformerAdapter
from benchmark.models.registry import create_model_adapter
from benchmark.models.whisper import WhisperAdapter
from benchmark.runner import BenchmarkResultRow, _write_reports, auto_tune_batch_size


def test_default_config_is_valid_and_t4_ready() -> None:
    cfg = load_config(Path("configs/benchmark.yaml"))
    assert cfg.dtype == "float16"
    assert cfg.warmup_batches == 1
    assert cfg.target_vram_fraction == pytest.approx(0.85)
    assert cfg.simak_streaming is False

    models = {m.name: m for m in cfg.models}
    assert models["whisper-large-v3-turbo"].model_id == "openai/whisper-large-v3-turbo"
    assert (models["whisper-base"].batch_size or 0) >= (models["whisper-small"].batch_size or 0)
    assert (models["simak-asr-50m-turboctc"].batch_size or 0) >= (
        models["cahya-whisper-medium-id"].batch_size or 0
    )


def test_config_validation_rejects_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        BenchmarkConfig(target_vram_fraction=0.0)
    with pytest.raises(ValidationError):
        BenchmarkConfig(target_vram_fraction=1.5)
    with pytest.raises(ValidationError):
        BenchmarkConfig(warmup_batches=-1)
    with pytest.raises(ValidationError):
        BenchmarkConfig(max_audio_sec_per_batch=0.0)


def test_resolve_dtype_prefers_fp16_on_turing_and_bf16_on_ampere() -> None:
    cuda_dev = torch.device("cuda", 0)
    with (
        patch("torch.cuda.get_device_capability", return_value=(7, 5)),
        patch("torch.cuda.is_bf16_supported", return_value=True),
    ):
        assert resolve_dtype("auto", cuda_dev) == torch.float16

    with (
        patch("torch.cuda.get_device_capability", return_value=(8, 0)),
        patch("torch.cuda.is_bf16_supported", return_value=True),
    ):
        assert resolve_dtype("auto", cuda_dev) == torch.bfloat16

    assert resolve_dtype("float16", cuda_dev) == torch.float16
    assert resolve_dtype("auto", torch.device("cpu")) == torch.float32


def test_build_batches_fixed_and_duration_capped() -> None:
    # Durations: 2s, 4s, 6s, 10s at 16kHz
    audios = [np.zeros(sec * 16000, dtype=np.float32) for sec in (2, 4, 6, 10)]

    fixed = build_batches(audios, batch_size=3)
    assert [len(b) for b in fixed] == [3, 1]

    # Cap padded duration to 12s: [2s, 4s] -> 8s ok; +6s -> 18s > 12s split;
    # [6s] -> 6s ok; +10s -> 20s > 12s split; [10s].
    dynamic = build_batches(audios, batch_size=8, max_audio_sec_per_batch=12.0, sampling_rate=16000)
    assert [[len(a) // 16000 for a in b] for b in dynamic] == [[2, 4], [6], [10]]

    # Short-form Whisper minimum padded duration (30s) with 60s budget allows 2 samples per batch.
    whisper_batches = build_batches(
        audios[:3],
        batch_size=8,
        max_audio_sec_per_batch=60.0,
        sampling_rate=16000,
        min_padded_samples=30 * 16000,
    )
    assert [len(b) for b in whisper_batches] == [2, 1]


def test_whisper_splits_short_and_longform_and_pins_greedy() -> None:
    adapter = WhisperAdapter(
        name="whisper-test",
        model_id="openai/whisper-tiny",
        device="cpu",
        dtype="float32",
    )
    n_samples = 30 * 16000
    fake_fe = SimpleNamespace(n_samples=n_samples)
    fake_processor = MagicMock(feature_extractor=fake_fe)
    fake_processor.side_effect = lambda audios, **_: {
        "input_features": torch.zeros((len(audios), 80, 10)),
        "attention_mask": torch.ones((len(audios), 10)),
    }
    fake_processor.batch_decode.side_effect = lambda ids, **_: [f"t{int(x)}" for x in ids]

    seen_calls: list[dict] = []

    def fake_generate(**kwargs):
        seen_calls.append(kwargs)
        batch_len = kwargs["input_features"].shape[0]
        return torch.arange(batch_len)

    fake_model = MagicMock()
    fake_model.generate.side_effect = fake_generate
    adapter._processor = fake_processor
    adapter._model = fake_model

    audios = [
        np.zeros(5 * 16000, dtype=np.float32),   # short (idx 0)
        np.zeros(45 * 16000, dtype=np.float32),  # long (idx 1)
        np.zeros(10 * 16000, dtype=np.float32),  # short (idx 2)
    ]
    preds = adapter.transcribe_all(audios, batch_size=4)

    assert len(preds) == 3
    assert len(seen_calls) == 2
    assert seen_calls[0]["num_beams"] == 1
    assert seen_calls[0]["do_sample"] is False
    assert "return_timestamps" not in seen_calls[0]
    assert seen_calls[1]["return_timestamps"] is True
    assert seen_calls[1]["num_beams"] == 1
    assert seen_calls[1]["do_sample"] is False


def test_registry_passes_dtype_to_nemo_adapter() -> None:
    cfg = load_config(Path("configs/benchmark.yaml"))
    nemo_cfg = next(m for m in cfg.models if m.backend == "nemo_fastconformer")
    adapter = create_model_adapter(nemo_cfg, device="cpu", dtype="float16")
    assert isinstance(adapter, NeMoFastConformerAdapter)
    assert adapter.dtype_name == "float16"


def test_nemo_prefers_in_memory_arrays_and_falls_back_to_wav() -> None:
    adapter = NeMoFastConformerAdapter(
        name="parakeet-test",
        model_id="nvidia/parakeet-tdt-0.6b-v3",
        device="cpu",
        dtype="float32",
    )
    fake_model = MagicMock()
    fake_model.transcribe.return_value = [SimpleNamespace(text=" halo "), SimpleNamespace(text="dunia")]
    adapter._model = fake_model

    audios = [np.zeros(1600, dtype=np.float32), np.zeros(3200, dtype=np.float32)]
    assert adapter.transcribe_batch(audios) == ["halo", "dunia"]
    assert adapter._supports_array_input is True
    passed_first = fake_model.transcribe.call_args.args[0]
    assert isinstance(passed_first[0], np.ndarray)

    # Simulate older NeMo rejecting numpy arrays.
    adapter._supports_array_input = None
    calls: list[object] = []

    def flaky_transcribe(inputs, **kwargs):
        calls.append(inputs[0])
        if isinstance(inputs[0], np.ndarray):
            raise TypeError("Expected file paths")
        return [SimpleNamespace(text="fallback")]

    fake_model.transcribe.side_effect = flaky_transcribe
    assert adapter.transcribe_batch(audios[:1]) == ["fallback"]
    assert adapter._supports_array_input is False
    assert isinstance(calls[0], np.ndarray)
    assert isinstance(calls[1], str) and calls[1].endswith(".wav")


def test_auto_tune_batch_size_respects_vram_budget_and_oom() -> None:
    adapter = MagicMock()
    adapter.name = "mock-model"
    adapter.device = torch.device("cuda", 0)
    audios = [np.zeros(16000, dtype=np.float32), np.zeros(48000, dtype=np.float32)]

    # 16 GiB total, 85% budget = 13.6 GiB. Simulate bs=1..4 fitting, bs=8 exceeding budget.
    total_bytes = 16 * 1024**3
    usage_by_bs = {1: 2 * 1024**3, 2: 4 * 1024**3, 4: 8 * 1024**3, 8: 15 * 1024**3}
    current_bs = {"val": 0}

    def fake_transcribe(batch, sampling_rate=16000):
        current_bs["val"] = len(batch)
        return [""] * len(batch)

    adapter.transcribe_batch.side_effect = fake_transcribe
    fake_props = SimpleNamespace(total_memory=total_bytes)

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_properties", return_value=fake_props),
        patch("torch.cuda.empty_cache"),
        patch("torch.cuda.reset_peak_memory_stats"),
        patch("torch.cuda.synchronize"),
        patch("torch.cuda.max_memory_allocated", side_effect=lambda *_: usage_by_bs[current_bs["val"]]),
    ):
        tuned = auto_tune_batch_size(
            adapter,
            audios,
            initial_batch_size=8,
            target_vram_fraction=0.85,
            max_batch_size=64,
        )
    assert tuned == 4


def test_cli_parser_accepts_fairness_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--dtype",
            "float16",
            "--auto-tune-batch",
            "--target-vram-fraction",
            "0.8",
            "--max-audio-sec-per-batch",
            "240",
            "--warmup-batches",
            "2",
            "--bs1",
        ]
    )
    assert args.dtype == "float16"
    assert args.auto_tune_batch is True
    assert args.target_vram_fraction == pytest.approx(0.8)
    assert args.max_audio_sec_per_batch == pytest.approx(240.0)
    assert args.warmup_batches == 2
    assert args.bs1 is True


def test_write_reports_includes_dtype_bs_vram_and_efficiency(tmp_path: Path) -> None:
    row = BenchmarkResultRow(
        model="simak-asr-50m-turboctc",
        model_id="framadhita/simak-asr-50m-turboctc",
        num_parameters=50_000_000,
        supports_pnc=True,
        dtype="float16",
        batch_size=64,
        max_audio_sec_per_batch=None,
        dataset="fleurs",
        hf_id="google/fleurs",
        dataset_has_pnc=True,
        in_distribution=False,
        num_samples=10,
        audio_duration_sec=100.0,
        wall_time_sec=1.0,
        rtfx=100.0,
        peak_vram_mb=2048.0,
        rtfx_per_gb_vram=50.0,
        peak_ram_mb=1024.0,
        wer_no_pnc=0.1,
        cer_no_pnc=0.04,
        wer_pnc=0.12,
        cer_pnc=0.05,
        punct_precision=0.8,
        punct_recall=0.75,
        punct_f1=0.77,
        case_accuracy=0.9,
    )
    _write_reports(tmp_path, [row])
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "| Dtype | BS |" in md
    assert "| Peak VRAM (MB) | RTFx/GB |" in md
    assert "| float16 | 64 |" in md
    assert "| 2048 | 50.0 |" in md
