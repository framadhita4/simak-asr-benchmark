import gc
import time
from typing import List, Optional

import numpy as np
import torch
from transformers import AutoModelForCTC, AutoProcessor

from benchmark.logging_utils import get_logger
from benchmark.models.base import ASRModelAdapter, resolve_device, resolve_dtype

logger = get_logger("benchmark.models.simak_asr")


class SimakASRAdapter(ASRModelAdapter):
    """Inference adapter for SimakASR-TurboCTC models on Hugging Face."""

    def __init__(
        self,
        name: str,
        model_id: str,
        supports_pnc: bool = True,
        language: str = "id",
        device: str = "auto",
        dtype: str = "auto",
        streaming: bool = False,
        trust_remote_code: bool = True,
    ) -> None:
        super().__init__(name=name, model_id=model_id, supports_pnc=supports_pnc, language=language)
        self.device = resolve_device(device)
        self.dtype = resolve_dtype(dtype, self.device)
        self._dtype = self.dtype
        self.streaming = streaming
        self.trust_remote_code = trust_remote_code
        self.processor = None
        self.model = None

    def load(self) -> None:
        t0 = time.perf_counter()
        logger.info("[HF Download] Downloading/loading processor for %s...", self.model_id)
        self.processor = AutoProcessor.from_pretrained(
            self.model_id, trust_remote_code=self.trust_remote_code
        )
        logger.info(
            "[HF Download] Downloading/loading model weights for %s (%s, %s)...",
            self.model_id,
            self.device,
            self.dtype,
        )
        self.model = AutoModelForCTC.from_pretrained(
            self.model_id,
            trust_remote_code=self.trust_remote_code,
            torch_dtype=self.dtype,
        ).to(self.device)
        self.model.eval()
        self._num_parameters = sum(p.numel() for p in self.model.parameters())
        logger.info(
            "Loaded %s (%.1fM params) in %.1fs",
            self.model_id,
            self._num_parameters / 1e6,
            time.perf_counter() - t0,
        )

    @torch.inference_mode()
    def _transcribe_streaming_single(self, audio: np.ndarray, sampling_rate: int) -> str:
        assert self.processor is not None and self.model is not None
        inputs = self.processor(
            audio=audio,
            sampling_rate=sampling_rate,
            return_tensors="pt",
            device=self.device,
        )
        feats = inputs["input_features"].to(device=self.device, dtype=self.dtype)
        feat_len = int(inputs["feature_lengths"][0].item())
        feats = feats[:, :feat_len, :]

        chunk_size = int(self.model.input_chunk_size)
        state = self.model.init_streaming_state(
            batch_size=1, device=self.device, dtype=self.dtype
        )
        blank_id = int(self.model.config.blank_id)

        collapsed: List[int] = []
        prev_tok: Optional[int] = None
        for start in range(0, feat_len, chunk_size):
            end = min(start + chunk_size, feat_len)
            chunk = feats[:, start:end, :]
            chunk_len = torch.tensor([end - start], device=self.device, dtype=torch.long)
            out = self.model.forward_chunk(chunk, state=state, chunk_lengths=chunk_len)
            state = out["state"]
            pred_ids = out["logits"].argmax(dim=-1)[0, : int(out["output_lengths"][0].item())]
            for tok in pred_ids.tolist():
                if tok != prev_tok and tok != blank_id:
                    collapsed.append(tok)
                prev_tok = tok

        return self.processor.decode(collapsed, skip_special_tokens=True).strip()

    @torch.inference_mode()
    def transcribe_batch(self, audios: List[np.ndarray], sampling_rate: int = 16000) -> List[str]:
        if self.processor is None or self.model is None:
            raise RuntimeError("SimakASRAdapter must be loaded before calling transcribe_batch.")

        if self.streaming:
            return [self._transcribe_streaming_single(a, sampling_rate) for a in audios]

        inputs = self.processor(
            audio=audios,
            sampling_rate=sampling_rate,
            return_tensors="pt",
            device=self.device,
        )
        input_features = inputs["input_features"].to(device=self.device, dtype=self.dtype)
        feature_lengths = inputs["feature_lengths"].to(device=self.device)
        generated_ids = self.model.generate(
            input_features=input_features,
            feature_lengths=feature_lengths,
        )
        texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        return [t.strip() for t in texts]

    def unload(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
