"""Argument-free CLI entrypoint for simak-asr-benchmark."""

from pathlib import Path

DEFAULT_CONFIG = Path("configs/benchmark.yaml")


def main() -> None:
    """Run the Indonesian ASR benchmark across all configured models and datasets."""
    # Print immediately before heavy ML imports (torch/transformers/datasets) finish loading.
    print("Initializing simak-bench (loading PyTorch/Hugging Face libraries)...", flush=True)

    from rich.console import Console
    from rich.table import Table

    from benchmark.config import load_config
    from benchmark.logging_utils import configure_logging, ensure_hf_auth, get_logger
    from benchmark.runner import run_benchmark

    configure_logging()
    logger = get_logger("benchmark.cli")
    ensure_hf_auth(logger)
    console = Console()

    logger.info("Loading benchmark config from %s", DEFAULT_CONFIG)
    cfg = load_config(DEFAULT_CONFIG)
    rows = run_benchmark(cfg)

    table = Table(title="Benchmark Summary")
    table.add_column("Model", style="green")
    table.add_column("Dataset", style="cyan")
    table.add_column("WER (No-PnC)", justify="right")
    table.add_column("CER (No-PnC)", justify="right")
    table.add_column("WER (PnC)", justify="right")
    table.add_column("Punct F1", justify="right")
    table.add_column("RTFx", justify="right")

    for r in rows:
        table.add_row(
            r.model,
            r.dataset,
            f"{r.wer_no_pnc * 100:.2f}%",
            f"{r.cer_no_pnc * 100:.2f}%",
            f"{r.wer_pnc * 100:.2f}%" if r.wer_pnc is not None else "-",
            f"{r.punct_f1 * 100:.2f}%" if r.punct_f1 is not None else "-",
            f"{r.rtfx:.1f}x",
        )
    console.print(table)
    console.print(f"\nReports saved to [bold]{cfg.output_dir}[/bold]")


if __name__ == "__main__":
    main()
