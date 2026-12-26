import csv
import json
import resource
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from rich.progress import Progress

from benchmark.config import BenchmarkConfig, DatasetConfig, ModelConfig
from benchmark.datasets import BenchmarkSample, load_benchmark_samples
from benchmark.evaluation import compute_asr_metrics, normalize_no_pnc, normalize_pnc
from benchmark.logging_utils import get_logger
from benchmark.models import ASRModelAdapter, build_batches, create_model_adapter

logger = get_logger("benchmark.runner")


@dataclass
class BenchmarkResultRow:
    """Single aggregated benchmark row for a (model, dataset) evaluation."""

    model: str
    model_id: str
    num_parameters: Optional[int]
    supports_pnc: bool
    dtype: str
    batch_size: int
    max_audio_sec_per_batch: Optional[float]
    dataset: str
    hf_id: str
    dataset_has_pnc: bool
    in_distribution: bool
    num_samples: int
    audio_duration_sec: float
    wall_time_sec: float
    rtfx: float
    peak_vram_mb: Optional[float]
    rtfx_per_gb_vram: Optional[float]
    peak_ram_mb: float
    wer_no_pnc: float
    cer_no_pnc: float
    wer_pnc: Optional[float]
    cer_pnc: Optional[float]
    punct_precision: Optional[float]
    punct_recall: Optional[float]
    punct_f1: Optional[float]
    case_accuracy: Optional[float]


def _cuda_device_index(adapter: ASRModelAdapter) -> int:
    device = getattr(adapter, "device", None)
    if isinstance(device, torch.device) and device.type == "cuda" and device.index is not None:
        return device.index
    return torch.cuda.current_device()


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def auto_tune_batch_size(
    adapter: ASRModelAdapter,
    audios: Sequence[np.ndarray],
    *,
    initial_batch_size: int,
    target_vram_fraction: float = 0.85,
    max_batch_size: int = 256,
    sampling_rate: int = 16000,
) -> int:
    """Find the largest power-of-2 batch size staying within `target_vram_fraction` of VRAM."""
    if not torch.cuda.is_available() or not audios:
        return initial_batch_size

    device_idx = _cuda_device_index(adapter)
    total_vram = torch.cuda.get_device_properties(device_idx).total_memory
    budget_bytes = int(total_vram * target_vram_fraction)
    probe_audio = max(audios, key=len)
    probe_dur = len(probe_audio) / sampling_rate

    candidates: List[int] = []
    bs = 1
    while bs <= max_batch_size:
        candidates.append(bs)
        bs *= 2

    best_bs = 1
    found_safe = False
    for candidate in candidates:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device_idx)
        try:
            adapter.transcribe_batch([probe_audio] * candidate, sampling_rate=sampling_rate)
            _sync_cuda()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            logger.info(
                "Auto-tune '%s': OOM at bs=%d (probe=%.1fs); stopping.",
                adapter.name,
                candidate,
                probe_dur,
            )
            break

        peak_bytes = torch.cuda.max_memory_allocated(device_idx)
        peak_mb = peak_bytes / (1024.0 * 1024.0)
        budget_mb = budget_bytes / (1024.0 * 1024.0)
        logger.info(
            "Auto-tune '%s': bs=%d -> peak VRAM %.1f MB / budget %.1f MB (probe=%.1fs)",
            adapter.name,
            candidate,
            peak_mb,
            budget_mb,
            probe_dur,
        )
        if peak_bytes <= budget_bytes:
            best_bs = candidate
            found_safe = True
        else:
            break

    torch.cuda.empty_cache()
    if not found_safe:
        logger.warning(
            "Auto-tune '%s': even bs=1 exceeded target VRAM budget (%.0f%%); using bs=1.",
            adapter.name,
            target_vram_fraction * 100.0,
        )
    return best_bs


def _run_warmup(
    adapter: ASRModelAdapter,
    audios: Sequence[np.ndarray],
    *,
    batch_size: int,
    max_audio_sec_per_batch: Optional[float],
    warmup_batches: int,
    sampling_rate: int = 16000,
) -> None:
    if warmup_batches <= 0 or not audios:
        return
    sample_batches = build_batches(
        audios,
        batch_size=batch_size,
        max_audio_sec_per_batch=max_audio_sec_per_batch,
        sampling_rate=sampling_rate,
    )
    for batch in sample_batches[:warmup_batches]:
        adapter.transcribe_batch(batch, sampling_rate=sampling_rate)
    _sync_cuda()


def _get_peak_ram_mb() -> float:
    # ru_maxrss is in KiB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _write_predictions_jsonl(
    out_path: Path,
    samples: List[BenchmarkSample],
    predictions: List[str],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for sample, pred in zip(samples, predictions):
            record = {
                "sample_id": sample.sample_id,
                "duration_sec": round(sample.duration_sec, 3),
                "reference_raw": sample.reference_text,
                "prediction_raw": pred,
                "reference_pnc": normalize_pnc(sample.reference_text),
                "prediction_pnc": normalize_pnc(pred),
                "reference_no_pnc": normalize_no_pnc(sample.reference_text),
                "prediction_no_pnc": normalize_no_pnc(pred),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.2f}%" if val is not None else "-"


def _write_reports(output_dir: Path, rows: List[BenchmarkResultRow]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    dicts = [asdict(r) for r in rows]

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(dicts, f, indent=2, ensure_ascii=False)

    if dicts:
        fieldnames = list(dicts[0].keys())
        with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(dicts)

    md_lines = [
        "# Indonesian ASR Benchmark Report",
        "",
        "| Model | Params | Dtype | BS | Dataset | In-Dist | Samples | Audio (s) | RTFx | Peak VRAM (MB) | RTFx/GB | WER (No-PnC) | CER (No-PnC) | WER (PnC) | CER (PnC) | Punct F1 | Case Acc |",
        "|---|---:|:---:|---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        params_m = f"{r.num_parameters / 1e6:.1f}M" if r.num_parameters else "-"
        in_dist = "Yes" if r.in_distribution else "No"
        vram_str = f"{r.peak_vram_mb:.0f}" if r.peak_vram_mb is not None else "-"
        eff_str = f"{r.rtfx_per_gb_vram:.1f}" if r.rtfx_per_gb_vram is not None else "-"
        md_lines.append(
            f"| {r.model} | {params_m} | {r.dtype} | {r.batch_size} | {r.dataset} | {in_dist} | "
            f"{r.num_samples} | {r.audio_duration_sec:.1f} | {r.rtfx:.1f}x | {vram_str} | {eff_str} | "
            f"{_fmt_pct(r.wer_no_pnc)} | {_fmt_pct(r.cer_no_pnc)} | "
            f"{_fmt_pct(r.wer_pnc)} | {_fmt_pct(r.cer_pnc)} | "
            f"{_fmt_pct(r.punct_f1)} | {_fmt_pct(r.case_accuracy)} |"
        )
    (output_dir / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def run_benchmark(cfg: BenchmarkConfig) -> List[BenchmarkResultRow]:
    """Run all configured models across all configured datasets and write benchmark artifacts."""
    selected_datasets: List[DatasetConfig] = [d for d in cfg.datasets if d.enabled]
    selected_models: List[ModelConfig] = [m for m in cfg.models if m.enabled]

    if not selected_datasets:
        raise ValueError("No datasets selected to benchmark.")
    if not selected_models:
        raise ValueError("No models selected to benchmark.")

    logger.info(
        "Benchmark plan: %d model(s) [%s] x %d dataset(s) [%s]",
        len(selected_models),
        ", ".join(m.name for m in selected_models),
        len(selected_datasets),
        ", ".join(d.name for d in selected_datasets),
    )

    loaded_datasets: Dict[str, List[BenchmarkSample]] = {}
    for d_cfg in selected_datasets:
        logger.info("Preparing dataset '%s' (%s)...", d_cfg.name, d_cfg.hf_id)
        samples = load_benchmark_samples(d_cfg, max_samples=cfg.max_samples)
        if not samples:
            logger.warning("Dataset '%s' returned 0 samples, skipping.", d_cfg.name)
            continue
        loaded_datasets[d_cfg.name] = samples
        total_dur = sum(s.duration_sec for s in samples)
        logger.info(
            "Dataset '%s' ready: %d samples (%.2f min), has_pnc=%s, in_dist=%s",
            d_cfg.name,
            len(samples),
            total_dur / 60.0,
            d_cfg.has_pnc,
            d_cfg.in_distribution,
        )

    results: List[BenchmarkResultRow] = []

    for m_cfg in selected_models:
        logger.info("Preparing model '%s' (%s, backend=%s)...", m_cfg.name, m_cfg.model_id, m_cfg.backend)
        adapter = create_model_adapter(
            m_cfg,
            device=cfg.device,
            dtype=cfg.dtype,
            simak_streaming=cfg.simak_streaming,
        )
        adapter.load()
        base_batch_size = cfg.fixed_batch_size or m_cfg.batch_size or cfg.batch_size
        max_audio_sec = (
            None
            if cfg.fixed_batch_size is not None
            else (m_cfg.max_audio_sec_per_batch or cfg.max_audio_sec_per_batch)
        )
        logger.info(
            "Model '%s' ready: dtype=%s, base_batch_size=%d, max_audio_sec_per_batch=%s",
            m_cfg.name,
            adapter.dtype_name,
            base_batch_size,
            max_audio_sec,
        )

        try:
            for d_cfg in selected_datasets:
                if d_cfg.name not in loaded_datasets:
                    continue
                samples = loaded_datasets[d_cfg.name]

                # Sort by audio duration for length-bucketed batching (minimizes padding waste).
                order = sorted(range(len(samples)), key=lambda i: samples[i].duration_sec)
                ordered_audios = [samples[i].audio for i in order]

                if cfg.fixed_batch_size is None and cfg.auto_tune_batch:
                    batch_size = auto_tune_batch_size(
                        adapter,
                        ordered_audios,
                        initial_batch_size=base_batch_size,
                        target_vram_fraction=cfg.target_vram_fraction,
                        max_batch_size=cfg.max_auto_batch_size,
                        sampling_rate=16000,
                    )
                else:
                    batch_size = base_batch_size

                if cfg.warmup_batches > 0:
                    logger.info(
                        "Warming up '%s' on '%s' (%d batch(es), bs=%d)...",
                        m_cfg.name,
                        d_cfg.name,
                        cfg.warmup_batches,
                        batch_size,
                    )
                    _run_warmup(
                        adapter,
                        ordered_audios,
                        batch_size=batch_size,
                        max_audio_sec_per_batch=max_audio_sec,
                        warmup_batches=cfg.warmup_batches,
                        sampling_rate=16000,
                    )

                device_idx = _cuda_device_index(adapter) if torch.cuda.is_available() else 0
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(device_idx)
                    _sync_cuda()

                t0 = time.perf_counter()
                with Progress() as progress:
                    task_id = progress.add_task(
                        f"{m_cfg.name} -> {d_cfg.name} (bs={batch_size}, {adapter.dtype_name})",
                        total=len(ordered_audios),
                    )
                    ordered_preds = adapter.transcribe_all(
                        ordered_audios,
                        sampling_rate=16000,
                        batch_size=batch_size,
                        max_audio_sec_per_batch=max_audio_sec,
                        on_advance=lambda n: progress.advance(task_id, n),
                    )
                _sync_cuda()
                wall_time = max(time.perf_counter() - t0, 1e-6)

                predictions = [""] * len(samples)
                for orig_idx, pred in zip(order, ordered_preds):
                    predictions[orig_idx] = pred

                audio_dur = sum(s.duration_sec for s in samples)
                rtfx = audio_dur / wall_time
                peak_vram_mb = (
                    torch.cuda.max_memory_allocated(device_idx) / (1024.0 * 1024.0)
                    if torch.cuda.is_available()
                    else None
                )
                rtfx_per_gb_vram = (
                    round(rtfx / (peak_vram_mb / 1024.0), 2)
                    if peak_vram_mb is not None and peak_vram_mb > 0
                    else None
                )
                peak_ram_mb = _get_peak_ram_mb()

                evaluate_pnc = d_cfg.has_pnc and m_cfg.supports_pnc
                metrics = compute_asr_metrics(
                    references=[s.reference_text for s in samples],
                    hypotheses=predictions,
                    evaluate_pnc=evaluate_pnc,
                )

                if cfg.save_predictions:
                    pred_file = cfg.output_dir / "predictions" / f"{m_cfg.name}__{d_cfg.name}.jsonl"
                    _write_predictions_jsonl(pred_file, samples, predictions)

                row = BenchmarkResultRow(
                    model=m_cfg.name,
                    model_id=m_cfg.model_id,
                    num_parameters=adapter.num_parameters,
                    supports_pnc=m_cfg.supports_pnc,
                    dtype=adapter.dtype_name,
                    batch_size=batch_size,
                    max_audio_sec_per_batch=max_audio_sec,
                    dataset=d_cfg.name,
                    hf_id=d_cfg.hf_id,
                    dataset_has_pnc=d_cfg.has_pnc,
                    in_distribution=d_cfg.in_distribution,
                    num_samples=metrics.num_samples,
                    audio_duration_sec=round(audio_dur, 2),
                    wall_time_sec=round(wall_time, 2),
                    rtfx=round(rtfx, 2),
                    peak_vram_mb=round(peak_vram_mb, 1) if peak_vram_mb is not None else None,
                    rtfx_per_gb_vram=rtfx_per_gb_vram,
                    peak_ram_mb=round(peak_ram_mb, 1),
                    wer_no_pnc=metrics.wer_no_pnc,
                    cer_no_pnc=metrics.cer_no_pnc,
                    wer_pnc=metrics.wer_pnc,
                    cer_pnc=metrics.cer_pnc,
                    punct_precision=metrics.punct_precision,
                    punct_recall=metrics.punct_recall,
                    punct_f1=metrics.punct_f1,
                    case_accuracy=metrics.case_accuracy,
                )
                results.append(row)
                _write_reports(cfg.output_dir, results)
                logger.info(
                    "Finished %s on %s (bs=%d, %s): WER(No-PnC)=%.2f%%, WER(PnC)=%s, RTFx=%.1fx, PeakVRAM=%s",
                    m_cfg.name,
                    d_cfg.name,
                    row.batch_size,
                    row.dtype,
                    row.wer_no_pnc * 100.0,
                    f"{row.wer_pnc * 100:.2f}%" if row.wer_pnc is not None else "-",
                    row.rtfx,
                    f"{row.peak_vram_mb:.0f}MB" if row.peak_vram_mb is not None else "-",
                )
        finally:
            adapter.unload()

    return results
