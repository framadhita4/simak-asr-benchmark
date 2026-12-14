from abc import ABC, abstractmethod
from typing import List, Optional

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

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and clear accelerator caches."""
