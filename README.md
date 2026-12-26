# Simak ASR Benchmark

Benchmarking suite managed with `uv` for evaluating [`framadhita/simak-asr-50m-turboctc`](https://huggingface.co/framadhita/simak-asr-50m-turboctc) against baseline models (`openai/whisper-tiny`, `openai/whisper-small`, `nvidia/parakeet-tdt-0.6b-v3`, `Xavrir/beo-tdt-0.6b-v1`) across Indonesian ASR datasets with and without Punctuation & Capitalization (PnC).

## Setup

```bash
uv sync --extra nemo --extra dev
```

> **Note on gated/auth datasets:** `speechcolab/gigaspeech2` and `mozilla-foundation/common_voice_17_0` require accepting dataset terms on Hugging Face and authenticating via `hf auth login` (or setting `HF_TOKEN`).

## Run Benchmark

Runs all enabled models and datasets defined in `configs/benchmark.yaml`:

```bash
uv run simak-bench
```

List configured datasets and models:

```bash
uv run simak-bench --list
```

Run specific dataset(s) and/or model(s) (space- or comma-separated; explicitly selected entries run even if `enabled: false`):

```bash
uv run simak-bench -d fleurs -m whisper-tiny
uv run simak-bench --datasets fleurs gigaspeech2 --models simak-asr-50m-turboctc whisper-small
uv run simak-bench --datasets fleurs,gigaspeech2 --models whisper-tiny,whisper-small
uv run simak-bench --config configs/benchmark.yaml -d fleurs -m whisper-tiny
```

Fair GPU T4 benchmarking options:

```bash
# Throughput track: auto-tune batch size to ~85% VRAM on each model + FP16
uv run simak-bench --dtype float16 --auto-tune-batch --target-vram-fraction 0.85

# Dynamic duration-based batching (caps padded audio seconds per batch)
uv run simak-bench --dtype float16 --max-audio-sec-per-batch 240

# Single-stream latency track (forces bs=1 for every model)
uv run simak-bench --dtype float16 --bs1
```

## Outputs

Results are written to `results/`:

- `results/summary.json`
- `results/summary.csv`
- `results/report.md`
- `results/predictions/<model>__<dataset>.jsonl`

## Tests

```bash
uv run pytest
```
