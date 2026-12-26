"""CLI entrypoint for simak-asr-benchmark."""

import argparse
from pathlib import Path
from typing import Optional

from pydantic import ValidationError

from benchmark.config import BenchmarkConfig, filter_config, load_config

DEFAULT_CONFIG = Path("configs/benchmark.yaml")


def _parse_name_list(raw_values: Optional[list[str]], flag: str) -> Optional[list[str]]:
    if raw_values is None:
        return None
    seen: set[str] = set()
    names: list[str] = []
    for raw in raw_values:
        for part in raw.split(","):
            name = part.strip()
            if name and name not in seen:
                seen.add(name)
                names.append(name)
    if not names:
        raise ValueError(f"{flag} requires at least one non-empty name.")
    return names


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for simak-bench."""
    parser = argparse.ArgumentParser(
        prog="simak-bench",
        description="Run the Indonesian ASR benchmark for selected models and datasets.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to benchmark YAML config (default: configs/benchmark.yaml).",
    )
    parser.add_argument(
        "-d",
        "--datasets",
        action="extend",
        nargs="+",
        metavar="NAME",
        default=None,
        help="Dataset name(s) to run (space- or comma-separated). Defaults to enabled datasets in config.",
    )
    parser.add_argument(
        "-m",
        "--models",
        action="extend",
        nargs="+",
        metavar="NAME",
        default=None,
        help="Model name(s) to run (space- or comma-separated). Defaults to enabled models in config.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available datasets and models from the config and exit.",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default=None,
        help="Override inference dtype (use float16 on T4 GPUs).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Force a fixed batch size for all models (disables auto-tuning and duration cap).",
    )
    parser.add_argument(
        "--bs1",
        action="store_true",
        help="Shortcut for --batch-size 1 (single-stream latency track).",
    )
    parser.add_argument(
        "--auto-tune-batch",
        action="store_true",
        help="Auto-tune per-model batch size to stay within --target-vram-fraction.",
    )
    parser.add_argument(
        "--target-vram-fraction",
        type=float,
        default=None,
        help="Target peak VRAM fraction for --auto-tune-batch (default: 0.85).",
    )
    parser.add_argument(
        "--max-audio-sec-per-batch",
        type=float,
        default=None,
        help="Cap total padded audio seconds per batch for dynamic duration-based batching.",
    )
    parser.add_argument(
        "--warmup-batches",
        type=int,
        default=None,
        help="Number of warmup batches run before timing each (model, dataset) evaluation.",
    )
    return parser


def _print_available(cfg: BenchmarkConfig, config_path: Path) -> None:
    print(f"Datasets ({config_path}):")
    if cfg.datasets:
        for d in cfg.datasets:
            status = "enabled" if d.enabled else "disabled"
            print(f"  - {d.name} ({status})")
    else:
        print("  (none)")

    print(f"\nModels ({config_path}):")
    if cfg.models:
        for m in cfg.models:
            status = "enabled" if m.enabled else "disabled"
            print(f"  - {m.name} ({status})")
    else:
        print("  (none)")


def main(argv: Optional[list[str]] = None) -> None:
    """Run the Indonesian ASR benchmark across selected models and datasets."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        dataset_names = _parse_name_list(args.datasets, "--datasets")
        model_names = _parse_name_list(args.models, "--models")
    except ValueError as exc:
        parser.error(str(exc))

    if not args.config.is_file():
        parser.error(f"Config file not found: {args.config}")

    cfg = load_config(args.config)

    if args.list:
        _print_available(cfg, args.config)
        return

    if args.bs1 and args.batch_size is not None and args.batch_size != 1:
        parser.error("Cannot combine --bs1 with a different --batch-size.")

    overrides: dict[str, object] = {}
    if args.dtype is not None:
        overrides["dtype"] = args.dtype
    if args.bs1:
        overrides["fixed_batch_size"] = 1
    elif args.batch_size is not None:
        overrides["fixed_batch_size"] = args.batch_size
    if args.auto_tune_batch:
        overrides["auto_tune_batch"] = True
    if args.target_vram_fraction is not None:
        overrides["target_vram_fraction"] = args.target_vram_fraction
    if args.max_audio_sec_per_batch is not None:
        overrides["max_audio_sec_per_batch"] = args.max_audio_sec_per_batch
    if args.warmup_batches is not None:
        overrides["warmup_batches"] = args.warmup_batches
    if overrides:
        try:
            cfg = cfg.model_copy(update=overrides)
            cfg = BenchmarkConfig.model_validate(cfg.model_dump())
        except ValidationError as exc:
            parser.error(f"Invalid CLI override: {exc}")

    try:
        cfg = filter_config(cfg, datasets=dataset_names, models=model_names)
    except ValueError as exc:
        parser.error(str(exc))

    if not cfg.datasets:
        parser.error("No datasets selected to benchmark.")
    if not cfg.models:
        parser.error("No models selected to benchmark.")

    # Print immediately before heavy ML imports (torch/transformers/datasets) finish loading.
    print("Initializing simak-bench (loading PyTorch/Hugging Face libraries)...", flush=True)

    from rich.console import Console
    from rich.table import Table

    from benchmark.logging_utils import configure_logging, ensure_hf_auth, get_logger
    from benchmark.runner import run_benchmark

    configure_logging()
    logger = get_logger("benchmark.cli")
    ensure_hf_auth(logger)
    console = Console()

    logger.info("Loading benchmark config from %s", args.config)
    rows = run_benchmark(cfg)

    table = Table(title="Benchmark Summary")
    table.add_column("Model", style="green")
    table.add_column("Dtype", justify="center")
    table.add_column("BS", justify="right")
    table.add_column("Dataset", style="cyan")
    table.add_column("WER (No-PnC)", justify="right")
    table.add_column("CER (No-PnC)", justify="right")
    table.add_column("WER (PnC)", justify="right")
    table.add_column("Punct F1", justify="right")
    table.add_column("RTFx", justify="right")
    table.add_column("VRAM (MB)", justify="right")

    for r in rows:
        table.add_row(
            r.model,
            r.dtype,
            str(r.batch_size),
            r.dataset,
            f"{r.wer_no_pnc * 100:.2f}%",
            f"{r.cer_no_pnc * 100:.2f}%",
            f"{r.wer_pnc * 100:.2f}%" if r.wer_pnc is not None else "-",
            f"{r.punct_f1 * 100:.2f}%" if r.punct_f1 is not None else "-",
            f"{r.rtfx:.1f}x",
            f"{r.peak_vram_mb:.0f}" if r.peak_vram_mb is not None else "-",
        )
    console.print(table)
    console.print(f"\nReports saved to [bold]{cfg.output_dir}[/bold]")


if __name__ == "__main__":
    main()
