import gc
import time
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from benchmark.logging_utils import get_logger
from benchmark.models.base import ASRModelAdapter, resolve_device, resolve_dtype

logger = get_logger("benchmark.models.whisper")


class WhisperAdapter(ASRModelAdapter):
    """Inference adapter for Whisper checkpoints using native `generate()` for short- and long-form audio."""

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
        self._processor = None
        self._model = None

    def load(self) -> None:
        t0 = time.perf_counter()
        logger.info("[HF Download] Downloading/loading Whisper processor for %s...", self.model_id)
        self._processor = AutoProcessor.from_pretrained(self.model_id)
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
        logger.info(
            "Loaded %s (%.1fM params) in %.1fs",
            self.model_id,
            self._num_parameters / 1e6,
            time.perf_counter() - t0,
        )

    @torch.inference_mode()
    def transcribe_batch(self, audios: List[np.ndarray], sampling_rate: int = 16000) -> List[str]:
        if self._processor is None or self._model is None:
            raise RuntimeError("WhisperAdapter must be loaded before calling transcribe_batch.")
        if not audios:
            return []

        max_samples = max(len(a) for a in audios)
        is_longform = max_samples > self._processor.feature_extractor.n_samples
        inputs = self._processor(
            audios,
            sampling_rate=sampling_rate,
            truncation=False,
            padding="longest" if is_longform else "max_length",
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_features = inputs["input_features"].to(device=self.device, dtype=self.dtype)
        attention_mask = inputs["attention_mask"].to(device=self.device)

        generate_kwargs: Dict[str, Any] = {"task": "transcribe"}
        if self.language:
            generate_kwargs["language"] = self.language
        if is_longform:
            # Whisper's native Section 3.8 long-form chunking requires timestamp prediction.
            generate_kwargs["return_timestamps"] = True

        generated_ids = self._model.generate(
            input_features=input_features,
            attention_mask=attention_mask,
            **generate_kwargs,
        )
        texts = self._processor.batch_decode(generated_ids, skip_special_tokens=True)
        return [t.strip() for t in texts]

    def unload(self) -> None:
        self._processor = None
        self._model = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
