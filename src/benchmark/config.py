from pathlib import Path
from typing import Literal, Optional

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
    backend: Literal["simak_asr", "whisper", "nemo_fastconformer"]
    supports_pnc: bool = True
    language: str = "id"
    batch_size: Optional[int] = None
    trust_remote_code: bool = False
    nemo_filename: Optional[str] = None
    enabled: bool = True


class BenchmarkConfig(BaseModel):
    """Top-level benchmark run configuration."""

    output_dir: Path = Field(default=Path("results"))
    device: str = "auto"
    dtype: str = "auto"
    batch_size: int = 8
    max_samples: Optional[int] = None
    simak_streaming: bool = False
    save_predictions: bool = True
    datasets: list[DatasetConfig] = Field(default_factory=list)
    models: list[ModelConfig] = Field(default_factory=list)


def load_config(path: Path) -> BenchmarkConfig:
    """Load and validate a YAML benchmark configuration file."""
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return BenchmarkConfig.model_validate(raw)
