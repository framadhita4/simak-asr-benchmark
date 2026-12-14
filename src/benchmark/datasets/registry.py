from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download

from benchmark.config import DatasetConfig
from benchmark.datasets.audio import TARGET_SAMPLE_RATE, to_mono_16k
from benchmark.logging_utils import get_logger

_TEXT_FALLBACK_COLUMNS = ("raw_transcription", "transcription", "sentence", "text")
logger = get_logger("benchmark.datasets")


@dataclass
class BenchmarkSample:
    sample_id: str
    audio: Any  # np.ndarray (float32, 16 kHz mono)
    sampling_rate: int
    duration_sec: float
    reference_text: str


def _load_gigaspeech2_transcripts(hf_id: str, lang: str, split: str) -> Dict[str, str]:
    """Download and parse `<segment_id>\\t<text>` TSV for GigaSpeech 2."""
    tsv_relpath = f"data/{lang}/{split}.tsv"
    logger.info("[HF Download] Fetching transcript TSV %s:%s", hf_id, tsv_relpath)
    tsv_path = Path(
        hf_hub_download(repo_id=hf_id, filename=tsv_relpath, repo_type="dataset")
    )
    mapping: Dict[str, str] = {}
    with tsv_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or "\t" not in line:
                continue
            seg_id, text = line.split("\t", 1)
            mapping[seg_id.strip()] = text.strip()
    return mapping


def _extract_text(row: Dict[str, Any], preferred_col: str) -> str:
    """Resolve reference text from `preferred_col` or standard fallback columns."""
    if preferred_col in row and row[preferred_col] is not None:
        return str(row[preferred_col]).strip()
    for col in _TEXT_FALLBACK_COLUMNS:
        if col in row and row[col] is not None:
            return str(row[col]).strip()
    raise KeyError(
        f"Could not find text column '{preferred_col}' or fallbacks {_TEXT_FALLBACK_COLUMNS} "
        f"in row keys: {list(row.keys())}"
    )


def _matches_lang_filter(row: Dict[str, Any], cfg: DatasetConfig) -> bool:
    if not cfg.filter_lang_column or not cfg.filter_lang_values:
        return True
    val = str(row.get(cfg.filter_lang_column, "")).strip().lower()
    allowed = {v.strip().lower() for v in cfg.filter_lang_values}
    return val in allowed


def load_benchmark_samples(
    cfg: DatasetConfig,
    max_samples: Optional[int] = None,
) -> List[BenchmarkSample]:
    """Load and decode a configured Hugging Face dataset into `BenchmarkSample` items."""
    gigaspeech_map: Optional[Dict[str, str]] = None
    if cfg.hf_id == "speechcolab/gigaspeech2":
        lang = cfg.hf_config or "id"
        gigaspeech_map = _load_gigaspeech2_transcripts(cfg.hf_id, lang=lang, split=cfg.split)

    load_kwargs: Dict[str, Any] = {
        "path": cfg.hf_id,
        "split": cfg.split,
        "streaming": cfg.streaming_load,
        "trust_remote_code": cfg.trust_remote_code,
    }
    if cfg.hf_config is not None:
        load_kwargs["name"] = cfg.hf_config

    logger.info(
        "[HF Download] Downloading/loading dataset '%s' (repo=%s, config=%s, split=%s, streaming=%s)...",
        cfg.name,
        cfg.hf_id,
        cfg.hf_config,
        cfg.split,
        cfg.streaming_load,
    )
    dataset: Iterable[Dict[str, Any]] = load_dataset(**load_kwargs)
    if hasattr(dataset, "cast_column"):
        try:
            dataset = dataset.cast_column(cfg.audio_column, Audio(sampling_rate=TARGET_SAMPLE_RATE))
        except Exception:
            # Streaming WebDataset archives or custom columns may decode during iteration.
            pass

    logger.info("Decoding and resampling '%s' audio samples to 16 kHz...", cfg.name)
    samples: List[BenchmarkSample] = []
    for idx, row in enumerate(dataset):
        if not _matches_lang_filter(row, cfg):
            continue

        if gigaspeech_map is not None:
            key = str(row.get("__key__", ""))
            stem = Path(key).stem if key else ""
            ref_text = gigaspeech_map.get(key) or gigaspeech_map.get(stem) or ""
            ref_text = ref_text.strip()
        else:
            ref_text = _extract_text(row, cfg.text_column)

        if not ref_text:
            continue

        if cfg.audio_column not in row or row[cfg.audio_column] is None:
            continue

        waveform, sr = to_mono_16k(row[cfg.audio_column], target_sr=TARGET_SAMPLE_RATE)
        if waveform.size == 0:
            continue

        sample_id = str(row.get("id") or row.get("__key__") or row.get("path") or idx)
        samples.append(
            BenchmarkSample(
                sample_id=sample_id,
                audio=waveform,
                sampling_rate=sr,
                duration_sec=float(waveform.shape[0]) / float(sr),
                reference_text=ref_text,
            )
        )
        if len(samples) % 200 == 0:
            logger.info("  [%s] decoded %d samples...", cfg.name, len(samples))

        if max_samples is not None and len(samples) >= max_samples:
            break

    return samples
