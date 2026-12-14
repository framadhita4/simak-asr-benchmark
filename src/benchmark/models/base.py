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
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


class ASRModelAdapter(ABC):
    """Unified adapter interface for benchmarking heterogeneous ASR models."""

    def __init__(self, name: str, model_id: str, supports_pnc: bool, language: str = "id") -> None:
        self.name = name
        self.model_id = model_id
        self.supports_pnc = supports_pnc
        self.language = language
        self._num_parameters: Optional[int] = None

    @property
    def num_parameters(self) -> Optional[int]:
        """Return total model parameter count once loaded."""
        return self._num_parameters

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
        on_advance: Optional[Callable[[int], None]] = None,
    ) -> List[str]:
        """Transcribe all waveforms in `audios`, optionally reporting progress via `on_advance`."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        preds: List[str] = []
        for start in range(0, len(audios), batch_size):
            batch = list(audios[start : start + batch_size])
            batch_preds = self.transcribe_batch(batch, sampling_rate=sampling_rate)
            preds.extend(batch_preds)
            if on_advance is not None:
                on_advance(len(batch_preds))
        return preds

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and clear accelerator caches."""
