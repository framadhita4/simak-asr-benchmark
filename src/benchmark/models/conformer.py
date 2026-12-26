"""NeMo FastConformer / Parakeet-TDT adapter."""

import contextlib
import gc
import tempfile
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download

from benchmark.logging_utils import get_logger
from benchmark.models.base import ASRModelAdapter, resolve_device, resolve_dtype

logger = get_logger("benchmark.models.conformer")


class NeMoFastConformerAdapter(ASRModelAdapter):
    """Adapter for NVIDIA NeMo FastConformer/Parakeet checkpoints (requires `[nemo]` extra)."""

    def __init__(
        self,
        name: str,
        model_id: str,
        supports_pnc: bool = False,
        language: str = "id",
        device: str = "auto",
        dtype: str = "auto",
        nemo_filename: Optional[str] = None,
    ) -> None:
        super().__init__(name=name, model_id=model_id, supports_pnc=supports_pnc, language=language)
        self.device = resolve_device(device)
        self.dtype = resolve_dtype(dtype, self.device)
        self._dtype = self.dtype
        self.nemo_filename = nemo_filename
        self._model = None
        self._supports_array_input: Optional[bool] = None

    def load(self) -> None:
        t0 = time.perf_counter()
        try:
            import nemo.collections.asr as nemo_asr  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "NeMo backend requires the `nemo` optional extra. "
                "Install it with: uv sync --extra nemo"
            ) from exc

        if self.nemo_filename:
            logger.info(
                "[HF Download] Downloading NeMo checkpoint %s:%s...",
                self.model_id,
                self.nemo_filename,
            )
            nemo_path = hf_hub_download(repo_id=self.model_id, filename=self.nemo_filename)
            logger.info("Restoring NeMo model from %s...", nemo_path)
            self._model = nemo_asr.models.ASRModel.restore_from(
                restore_path=nemo_path, map_location=self.device
            )
        else:
            try:
                logger.info(
                    "[HF Download] Downloading/loading NeMo model %s via from_pretrained...",
                    self.model_id,
                )
                self._model = nemo_asr.models.ASRModel.from_pretrained(
                    model_name=self.model_id, map_location=self.device
                )
            except Exception:
                # Fall back to nested `.nemo` discovery when repo root lacks config.
                logger.info(
                    "[HF Download] Scanning %s for nested .nemo checkpoint...",
                    self.model_id,
                )
                files = HfApi().list_repo_files(repo_id=self.model_id)
                nemo_files = sorted(f for f in files if f.endswith(".nemo"))
                if not nemo_files:
                    raise
                logger.info("[HF Download] Downloading %s:%s...", self.model_id, nemo_files[0])
                nemo_path = hf_hub_download(repo_id=self.model_id, filename=nemo_files[0])
                self._model = nemo_asr.models.ASRModel.restore_from(
                    restore_path=nemo_path, map_location=self.device
                )

        self._model = self._model.to(self.device)
        self._model.eval()
        self._num_parameters = sum(p.numel() for p in self._model.parameters())
        logger.info(
            "Loaded %s (%.1fM params, %s%s) in %.1fs",
            self.model_id,
            self._num_parameters / 1e6,
            self.dtype_name,
            " AMP autocast" if self._uses_amp() else "",
            time.perf_counter() - t0,
        )

    def _uses_amp(self) -> bool:
        return self.device.type == "cuda" and self.dtype in (torch.float16, torch.bfloat16)

    def _autocast_ctx(self):
        if self._uses_amp():
            return torch.amp.autocast(device_type="cuda", dtype=self.dtype)
        return contextlib.nullcontext()

    def _transcribe_via_wav(self, audios: List[np.ndarray], sampling_rate: int) -> list:
        assert self._model is not None
        with tempfile.TemporaryDirectory() as tmpdir:
            paths: List[str] = []
            for idx, audio in enumerate(audios):
                wav_path = str(Path(tmpdir) / f"utt_{idx}.wav")
                sf.write(wav_path, audio, sampling_rate)
                paths.append(wav_path)
            with self._autocast_ctx():
                return self._model.transcribe(paths, batch_size=len(paths), verbose=False)

    @torch.inference_mode()
    def transcribe_batch(self, audios: List[np.ndarray], sampling_rate: int = 16000) -> List[str]:
        if self._model is None:
            raise RuntimeError("NeMoFastConformerAdapter must be loaded before transcription.")
        if not audios:
            return []

        if self._supports_array_input is not False:
            try:
                with self._autocast_ctx():
                    outputs = self._model.transcribe(audios, batch_size=len(audios), verbose=False)
                self._supports_array_input = True
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "NeMo version for %s rejected in-memory arrays (%s); falling back to temp WAV I/O.",
                    self.model_id,
                    exc,
                )
                self._supports_array_input = False
                outputs = self._transcribe_via_wav(audios, sampling_rate)
        else:
            outputs = self._transcribe_via_wav(audios, sampling_rate)

        texts: List[str] = []
        for item in outputs:
            texts.append(item.text.strip() if hasattr(item, "text") else str(item).strip())
        return texts

    def unload(self) -> None:
        self._model = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
