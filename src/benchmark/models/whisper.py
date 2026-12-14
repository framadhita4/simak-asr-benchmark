import gc
import time
from typing import List

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

from benchmark.logging_utils import get_logger
from benchmark.models.base import ASRModelAdapter, resolve_device, resolve_dtype

logger = get_logger("benchmark.models.whisper")


class WhisperAdapter(ASRModelAdapter):
    """Inference adapter for Whisper checkpoints (handles arbitrary-length audio via 30s chunking)."""

    def __init__(
        self,
        name: str,
        model_id: str,
        supports_pnc: bool = True,
        language: str = "id",
        device: str = "auto",
        dtype: str = "auto",
    ) -> None:
        super().__init__(name=name, model_id=model_id, supports_pnc=supports_pnc, language=language)
        self.device = resolve_device(device)
        self.dtype = resolve_dtype(dtype, self.device)
        self._pipe = None
        self._model = None

    def load(self) -> None:
        t0 = time.perf_counter()
        logger.info("[HF Download] Downloading/loading Whisper processor for %s...", self.model_id)
        processor = AutoProcessor.from_pretrained(self.model_id)
        logger.info(
            "[HF Download] Downloading/loading Whisper weights for %s (%s, %s)...",
            self.model_id,
            self.device,
            self.dtype,
        )
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self._model.eval()
        self._num_parameters = sum(p.numel() for p in self._model.parameters())

        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=self._model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            chunk_length_s=30,
            torch_dtype=self.dtype,
            device=self.device,
        )
        logger.info(
            "Loaded %s (%.1fM params) in %.1fs",
            self.model_id,
            self._num_parameters / 1e6,
            time.perf_counter() - t0,
        )

    @torch.inference_mode()
    def transcribe_batch(self, audios: List[np.ndarray], sampling_rate: int = 16000) -> List[str]:
        if self._pipe is None:
            raise RuntimeError("WhisperAdapter must be loaded before calling transcribe_batch.")

        inputs = [{"array": a, "sampling_rate": sampling_rate} for a in audios]
        outputs = self._pipe(
            inputs,
            batch_size=len(audios),
            generate_kwargs={"language": self.language, "task": "transcribe"},
        )
        return [str(out.get("text", "")).strip() for out in outputs]

    def unload(self) -> None:
        self._pipe = None
        self._model = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
