from pathlib import Path

from rich.console import Console
from rich.table import Table

from simak_benchmark.config import load_config
from simak_benchmark.runner import run_benchmark

DEFAULT_CONFIG = Path("configs/benchmark.yaml")
console = Console()


def main() -> None:
    """Run the Indonesian ASR benchmark across all configured models and datasets."""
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
