from pathlib import Path
from typing import Literal, Optional, TypeVar

import yaml
from pydantic import BaseModel, Field


class DatasetConfig(BaseModel):
    """Configuration for a benchmark dataset."""

    name: str
    hf_id: str
    hf_config: Optional[str] = None
    split: str = "test"
    audio_column: str = "audio"
    text_column: str = "transcription"
    has_pnc: bool = True
    in_distribution: bool = False
    trust_remote_code: bool = False
    streaming_load: bool = False
    filter_lang_column: Optional[str] = None
    filter_lang_values: list[str] = Field(default_factory=list)
    enabled: bool = True


class ModelConfig(BaseModel):
    """Configuration for an ASR model under evaluation."""

    name: str
    model_id: str
    backend: Literal["simak_asr", "whisper", "nemo_fastconformer", "tinyasr"]
    supports_pnc: bool = True
    language: str = "id"
    batch_size: Optional[int] = Field(default=None, ge=1)
    max_audio_sec_per_batch: Optional[float] = Field(default=None, gt=0.0)
    trust_remote_code: bool = False
    nemo_filename: Optional[str] = None
    checkpoint_dir: Optional[str] = None
    enabled: bool = True


class BenchmarkConfig(BaseModel):
    """Top-level benchmark run configuration."""

    output_dir: Path = Field(default=Path("results"))
    device: str = "auto"
    dtype: Literal["auto", "float16", "bfloat16", "float32"] = "auto"
    batch_size: int = Field(default=8, ge=1)
    fixed_batch_size: Optional[int] = Field(default=None, ge=1)
    warmup_batches: int = Field(default=1, ge=0)
    auto_tune_batch: bool = False
    target_vram_fraction: float = Field(default=0.85, gt=0.0, le=1.0)
    max_auto_batch_size: int = Field(default=256, ge=1)
    max_audio_sec_per_batch: Optional[float] = Field(default=None, gt=0.0)
    max_samples: Optional[int] = Field(default=None, ge=1)
    simak_streaming: bool = False
    save_predictions: bool = True
    datasets: list[DatasetConfig] = Field(default_factory=list)
    models: list[ModelConfig] = Field(default_factory=list)


_ConfigEntryT = TypeVar("_ConfigEntryT", DatasetConfig, ModelConfig)


def _select_entries(
    entries: list[_ConfigEntryT],
    names: Optional[list[str]],
    kind: str,
) -> list[_ConfigEntryT]:
    if names is None:
        return [e for e in entries if e.enabled]

    available = {e.name: e for e in entries}
    unknown = [name for name in names if name not in available]
    if unknown:
        avail_str = ", ".join(available) or "(none)"
        raise ValueError(f"Unknown {kind}(s): {', '.join(unknown)}. Available: {avail_str}")

    requested = set(names)
    return [e.model_copy(update={"enabled": True}) for e in entries if e.name in requested]


def filter_config(
    cfg: BenchmarkConfig,
    datasets: Optional[list[str]] = None,
    models: Optional[list[str]] = None,
) -> BenchmarkConfig:
    """Return a copy of cfg filtered to the requested dataset and model names.

    When a list is None, entries with enabled=True are kept.
    Explicitly requested names are enabled even if marked enabled=False in the YAML.
    """
    selected_datasets = _select_entries(cfg.datasets, datasets, "dataset")
    selected_models = _select_entries(cfg.models, models, "model")
    return cfg.model_copy(update={"datasets": selected_datasets, "models": selected_models})


def load_config(path: Path) -> BenchmarkConfig:
    """Load and validate a YAML benchmark configuration file."""
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return BenchmarkConfig.model_validate(raw)
