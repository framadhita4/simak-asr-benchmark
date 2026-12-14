# Simak ASR Benchmark

Benchmarking suite managed with `uv` for evaluating [`framadhita/simak-asr-50m-turboctc`](https://huggingface.co/framadhita/simak-asr-50m-turboctc) against baseline models (`openai/whisper-tiny`, `openai/whisper-small`) across Indonesian ASR datasets with and without Punctuation & Capitalization (PnC).

## Setup

```bash
uv sync --extra dev
```

> **Note on gated/auth datasets:** `speechcolab/gigaspeech2` and `mozilla-foundation/common_voice_17_0` require accepting dataset terms on Hugging Face and authenticating via `hf auth login` (or setting `HF_TOKEN`).

## Run Benchmark

Runs all configured models across all 7 datasets defined in `configs/benchmark.yaml`:

```bash
uv run simak-bench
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
