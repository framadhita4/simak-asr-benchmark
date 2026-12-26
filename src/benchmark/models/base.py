from abc import ABC, abstractmethod
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve runtime device (`auto` -> CUDA if available, else MPS, else CPU)."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(dtype: str, device: torch.device) -> torch.dtype:
    """Resolve PyTorch dtype for inference."""
    if dtype == "float32":
        return torch.float32
    if dtype == "float16":
        return torch.float16
    if dtype == "bfloat16":
        return torch.bfloat16
    if device.type == "cuda":
        # Hardware BF16 Tensor Cores require Ampere (SM 8.0+); T4 (SM 7.5) should use FP16.
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def build_batches(
    audios: Sequence[np.ndarray],
    batch_size: int,
    max_audio_sec_per_batch: Optional[float] = None,
    sampling_rate: int = 16000,
    min_padded_samples: int = 0,
) -> List[List[np.ndarray]]:
    """Group waveforms into batches capped by item count and optional padded audio duration."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if max_audio_sec_per_batch is not None and max_audio_sec_per_batch <= 0:
        raise ValueError(f"max_audio_sec_per_batch must be > 0, got {max_audio_sec_per_batch}")
    if not audios:
        return []

    if max_audio_sec_per_batch is None:
        return [
            list(audios[start : start + batch_size]) for start in range(0, len(audios), batch_size)
        ]

    batches: List[List[np.ndarray]] = []
    current: List[np.ndarray] = []
    current_max_len = min_padded_samples
    for audio in audios:
        next_max_len = max(current_max_len, len(audio))
        projected_sec = (next_max_len / sampling_rate) * (len(current) + 1)
        if current and (len(current) >= batch_size or projected_sec > max_audio_sec_per_batch):
            batches.append(current)
            current = [audio]
            current_max_len = max(min_padded_samples, len(audio))
        else:
            current.append(audio)
            current_max_len = next_max_len
    if current:
        batches.append(current)
    return batches


class ASRModelAdapter(ABC):
    """Unified adapter interface for benchmarking heterogeneous ASR models."""

    def __init__(self, name: str, model_id: str, supports_pnc: bool, language: str = "id") -> None:
        self.name = name
        self.model_id = model_id
        self.supports_pnc = supports_pnc
        self.language = language
        self._num_parameters: Optional[int] = None
        self._dtype: Optional[torch.dtype] = None

    @property
    def num_parameters(self) -> Optional[int]:
        """Return total model parameter count once loaded."""
        return self._num_parameters

    @property
    def dtype_name(self) -> str:
        """Return resolved inference dtype name (e.g. 'float16', 'bfloat16', 'float32')."""
        if self._dtype is None:
            return "unknown"
        return str(self._dtype).replace("torch.", "")

    @abstractmethod
    def load(self) -> None:
        """Load weights and preprocessing components into memory."""

    @abstractmethod
    def transcribe_batch(self, audios: List[np.ndarray], sampling_rate: int = 16000) -> List[str]:
        """Transcribe a batch of 1D float32 mono waveforms at `sampling_rate`."""

    def transcribe_all(
        self,
        audios: Sequence[np.ndarray],
        sampling_rate: int = 16000,
        batch_size: int = 8,
        max_audio_sec_per_batch: Optional[float] = None,
        on_advance: Optional[Callable[[int], None]] = None,
    ) -> List[str]:
        """Transcribe all waveforms in `audios`, optionally reporting progress via `on_advance`."""
        batches = build_batches(
            audios,
            batch_size=batch_size,
            max_audio_sec_per_batch=max_audio_sec_per_batch,
            sampling_rate=sampling_rate,
        )
        preds: List[str] = []
        for batch in batches:
            batch_preds = self.transcribe_batch(batch, sampling_rate=sampling_rate)
            preds.extend(batch_preds)
            if on_advance is not None:
                on_advance(len(batch_preds))
        return preds

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and clear accelerator caches."""
