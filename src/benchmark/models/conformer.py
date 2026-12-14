"""NeMo FastConformer / Parakeet-TDT adapter."""

import gc
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download

from benchmark.models.base import ASRModelAdapter, resolve_device


class NeMoFastConformerAdapter(ASRModelAdapter):
    """Adapter for NVIDIA NeMo FastConformer/Parakeet checkpoints (requires `[nemo]` extra)."""

    def __init__(
        self,
        name: str,
        model_id: str,
        supports_pnc: bool = False,
        language: str = "id",
        device: str = "auto",
        nemo_filename: Optional[str] = None,
    ) -> None:
        super().__init__(name=name, model_id=model_id, supports_pnc=supports_pnc, language=language)
        self.device = resolve_device(device)
        self.nemo_filename = nemo_filename
        self._model = None

    def load(self) -> None:
        try:
            import nemo.collections.asr as nemo_asr  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "NeMo backend requires the `nemo` optional extra. "
                "Install it with: uv sync --extra nemo"
            ) from exc

        if self.nemo_filename:
            nemo_path = hf_hub_download(repo_id=self.model_id, filename=self.nemo_filename)
            self._model = nemo_asr.models.ASRModel.restore_from(
                restore_path=nemo_path, map_location=self.device
            )
        else:
            try:
                self._model = nemo_asr.models.ASRModel.from_pretrained(
                    model_name=self.model_id, map_location=self.device
                )
            except Exception:
                # Fall back to nested `.nemo` discovery when repo root lacks config.
                files = HfApi().list_repo_files(repo_id=self.model_id)
                nemo_files = sorted(f for f in files if f.endswith(".nemo"))
                if not nemo_files:
                    raise
                nemo_path = hf_hub_download(repo_id=self.model_id, filename=nemo_files[0])
                self._model = nemo_asr.models.ASRModel.restore_from(
                    restore_path=nemo_path, map_location=self.device
                )

        self._model = self._model.to(self.device)
        self._model.eval()
        self._num_parameters = sum(p.numel() for p in self._model.parameters())

    def transcribe_batch(self, audios: List[np.ndarray], sampling_rate: int = 16000) -> List[str]:
        if self._model is None:
            raise RuntimeError("NeMoFastConformerAdapter must be loaded before transcription.")

        with tempfile.TemporaryDirectory() as tmpdir:
            paths: List[str] = []
            for idx, audio in enumerate(audios):
                wav_path = str(Path(tmpdir) / f"utt_{idx}.wav")
                sf.write(wav_path, audio, sampling_rate)
                paths.append(wav_path)
            outputs = self._model.transcribe(paths, batch_size=len(paths), verbose=False)

        texts: List[str] = []
        for item in outputs:
            texts.append(item.text.strip() if hasattr(item, "text") else str(item).strip())
        return texts

    def unload(self) -> None:
        self._model = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
