import io
from typing import Any, Tuple

import librosa
import numpy as np
import soundfile as sf

TARGET_SAMPLE_RATE = 16000


def to_mono_16k(audio_item: Any, target_sr: int = TARGET_SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """Convert a Hugging Face audio payload into a 1D float32 mono array at `target_sr`."""
    if isinstance(audio_item, dict):
        if audio_item.get("array") is not None and audio_item.get("sampling_rate") is not None:
            waveform = np.asarray(audio_item["array"], dtype=np.float32)
            sr = int(audio_item["sampling_rate"])
        elif audio_item.get("bytes") is not None:
            waveform, sr = sf.read(io.BytesIO(audio_item["bytes"]), dtype="float32", always_2d=False)
            waveform = np.asarray(waveform, dtype=np.float32)
        elif audio_item.get("path"):
            waveform, sr = sf.read(audio_item["path"], dtype="float32", always_2d=False)
            waveform = np.asarray(waveform, dtype=np.float32)
        else:
            raise ValueError(f"Unsupported audio dictionary keys: {list(audio_item.keys())}")
    elif isinstance(audio_item, (bytes, bytearray)):
        waveform, sr = sf.read(io.BytesIO(audio_item), dtype="float32", always_2d=False)
        waveform = np.asarray(waveform, dtype=np.float32)
    elif isinstance(audio_item, str):
        waveform, sr = sf.read(audio_item, dtype="float32", always_2d=False)
        waveform = np.asarray(waveform, dtype=np.float32)
    else:
        raise TypeError(f"Unsupported audio payload type: {type(audio_item)}")

    if waveform.ndim == 2:
        # Handle both (time, channels) from soundfile and (channels, time)
        if waveform.shape[0] <= 8 and waveform.shape[1] > waveform.shape[0]:
            waveform = waveform.mean(axis=0)
        else:
            waveform = waveform.mean(axis=1)
    elif waveform.ndim > 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {waveform.shape}")

    if sr != target_sr and waveform.size > 0:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        sr = target_sr

    return np.ascontiguousarray(waveform, dtype=np.float32), int(sr)
