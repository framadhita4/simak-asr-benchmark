"""Inference adapter for Telegram TinyASR (`TelegramMessenger/TinyASR`) Zipformer2 checkpoints."""

import gc
import json
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torchaudio
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from benchmark.logging_utils import get_logger
from benchmark.models.base import ASRModelAdapter, resolve_device, resolve_dtype
from benchmark.models.tinyasr_model import EOU_TOKEN, TinyASRZipformerModel

logger = get_logger("benchmark.models.tinyasr")

_IGNORED_PREFIXES = ("simple_am_proj.", "simple_lm_proj.")
_MIN_FBANK_FRAMES = 16


def _resolve_lang_index(text_config: Dict[str, str], language: str) -> int:
    """Resolve BCP-47 language code to TinyASR `lang.<idx>` embedding index."""
    lang_map: Dict[str, int] = {}
    for key, value in text_config.items():
        if key.startswith("lang.") and key.count(".") == 1:
            lang_map[value] = int(key.split(".", 1)[1])
    if language in lang_map:
        return lang_map[language]
    base_lang = language.split("-", 1)[0]
    for code, idx in lang_map.items():
        if code.split("-", 1)[0] == base_lang:
            return idx
    avail = ", ".join(sorted(lang_map)) or "(none)"
    raise ValueError(f"Language '{language}' not found in TinyASR checkpoint. Available: {avail}")


def decode_tinyasr_tokens(tokens: List[str], token_ids: List[int]) -> str:
    """Convert TinyASR token IDs to text matching `dkaraush/tinyasr/src/text.rs`."""
    pieces: List[str] = []
    for tid in token_ids:
        if tid < 3 or tid == EOU_TOKEN or tid >= len(tokens):
            continue
        piece = tokens[tid]
        if piece == "<unused>":
            continue
        pieces.append(piece)
    return "".join(pieces).replace("\u2581", " ").strip()


def extract_tinyasr_fbank(audio: np.ndarray, sampling_rate: int = 16000) -> torch.Tensor:
    """Compute Kaldi 80-bin log-mel fbank features matching `dkaraush/tinyasr/src/fbank.rs`."""
    waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
    return torchaudio.compliance.kaldi.fbank(
        waveform,
        sample_frequency=float(sampling_rate),
        frame_length=25.0,
        frame_shift=10.0,
        num_mel_bins=80,
        low_freq=20.0,
        high_freq=-400.0,
        dither=0.0,
        snip_edges=False,
        window_type="povey",
        remove_dc_offset=True,
        preemphasis_coefficient=0.97,
        use_energy=False,
        use_log_fbank=True,
        use_power=True,
        round_to_power_of_two=True,
    )


class TinyASRAdapter(ASRModelAdapter):
    """Adapter for Telegram TinyASR Zipformer2+TDT checkpoints on Hugging Face."""

    def __init__(
        self,
        name: str,
        model_id: str,
        checkpoint_dir: str = "checkpoints/float32/id-ms",
        supports_pnc: bool = True,
        language: str = "id",
        device: str = "auto",
        dtype: str = "auto",
    ) -> None:
        super().__init__(name=name, model_id=model_id, supports_pnc=supports_pnc, language=language)
        self.checkpoint_dir = checkpoint_dir.strip("/")
        self.device = resolve_device(device)
        self.dtype = resolve_dtype(dtype, self.device)
        self._dtype = self.dtype
        self._model: Optional[TinyASRZipformerModel] = None
        self._tokens: Optional[List[str]] = None
        self._lang_idx: int = 0

    def _download_checkpoint_file(self, filename: str) -> str:
        return hf_hub_download(repo_id=self.model_id, filename=f"{self.checkpoint_dir}/{filename}")

    def load(self) -> None:
        t0 = time.perf_counter()
        logger.info(
            "[HF Download] Downloading TinyASR metadata for %s:%s...",
            self.model_id,
            self.checkpoint_dir,
        )
        config_path = self._download_checkpoint_file("config.json")
        tokens_path = self._download_checkpoint_file("tokens.json")
        try:
            weights_path = self._download_checkpoint_file("model.safetensors")
        except Exception:
            logger.info("Falling back to model.dequantized.safetensors for %s", self.checkpoint_dir)
            weights_path = self._download_checkpoint_file("model.dequantized.safetensors")

        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        if config.get("architecture") != "zipformer":
            raise ValueError(
                f"Unsupported TinyASR architecture '{config.get('architecture')}' "
                f"in {self.checkpoint_dir}. Currently only 'zipformer' checkpoints are supported."
            )

        with open(tokens_path, "r", encoding="utf-8") as f:
            self._tokens = json.load(f)

        self._lang_idx = _resolve_lang_index(config.get("text_config", {}), self.language)
        raw_state = load_file(weights_path, device="cpu")
        state = {k: v for k, v in raw_state.items() if not k.startswith(_IGNORED_PREFIXES)}

        vocab_size = int(state["decoder.embedding.weight"].shape[0])
        lang_embed_rows = int(state["lang_embed.weight"].shape[0])
        has_lang_dec = "lang_dec.weight" in state
        lstm_hidden = (
            int(state["decoder.lstm.weight_hh_l0"].shape[1])
            if "decoder.lstm.weight_hh_l0" in state
            else 0
        )
        num_durations = (
            int(state["joiner.duration_linear.weight"].shape[0])
            if "joiner.duration_linear.weight" in state
            else 0
        )

        model = TinyASRZipformerModel(
            config["runtime_config"],
            vocab_size=vocab_size,
            lang_embed_rows=lang_embed_rows,
            has_lang_dec=has_lang_dec,
            lstm_hidden=lstm_hidden,
            num_durations=num_durations,
        )
        model.load_state_dict(state, strict=True)
        model = model.to(device=self.device, dtype=self.dtype)
        model.eval()

        self._model = model
        self._num_parameters = sum(p.numel() for p in model.parameters())
        logger.info(
            "Loaded %s:%s (%.1fM params, lang=%s[%d], %s) in %.1fs",
            self.model_id,
            self.checkpoint_dir,
            self._num_parameters / 1e6,
            self.language,
            self._lang_idx,
            self.dtype_name,
            time.perf_counter() - t0,
        )

    @torch.inference_mode()
    def transcribe_batch(self, audios: List[np.ndarray], sampling_rate: int = 16000) -> List[str]:
        if self._model is None or self._tokens is None:
            raise RuntimeError("TinyASRAdapter must be loaded before calling transcribe_batch.")
        if not audios:
            return []

        results = [""] * len(audios)
        valid_indices: List[int] = []
        valid_feats: List[torch.Tensor] = []
        for idx, audio in enumerate(audios):
            if audio.size == 0:
                continue
            feats = extract_tinyasr_fbank(audio, sampling_rate=sampling_rate)
            if feats.shape[0] < _MIN_FBANK_FRAMES:
                continue
            valid_indices.append(idx)
            valid_feats.append(feats)

        if not valid_feats:
            return results

        feat_lens = torch.tensor([f.shape[0] for f in valid_feats], dtype=torch.long)
        max_len = int(feat_lens.max().item())
        padded = torch.zeros(
            len(valid_feats), max_len, valid_feats[0].shape[1], dtype=torch.float32
        )
        for i, feats in enumerate(valid_feats):
            padded[i, : feats.shape[0]] = feats

        padded = padded.to(device=self.device, dtype=self.dtype)
        feat_lens = feat_lens.to(device=self.device)
        enc_out, enc_lens = self._model.forward_encoder(padded, feat_lens, lang_idx=self._lang_idx)

        for i, orig_idx in enumerate(valid_indices):
            enc_len = int(enc_lens[i].item())
            token_ids = self._model.greedy_decode_single(
                enc_out[i], enc_len, lang_idx=self._lang_idx
            )
            results[orig_idx] = decode_tinyasr_tokens(self._tokens, token_ids)

        return results

    def unload(self) -> None:
        self._model = None
        self._tokens = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
