from benchmark.config import ModelConfig
from benchmark.models.base import ASRModelAdapter
from benchmark.models.conformer import NeMoFastConformerAdapter
from benchmark.models.simak_asr import SimakASRAdapter
from benchmark.models.whisper import WhisperAdapter


def create_model_adapter(
    cfg: ModelConfig,
    device: str = "auto",
    dtype: str = "auto",
    simak_streaming: bool = False,
) -> ASRModelAdapter:
    """Instantiate the appropriate `ASRModelAdapter` for a `ModelConfig`."""
    if cfg.backend == "simak_asr":
        return SimakASRAdapter(
            name=cfg.name,
            model_id=cfg.model_id,
            supports_pnc=cfg.supports_pnc,
            language=cfg.language,
            device=device,
            dtype=dtype,
            streaming=simak_streaming,
            trust_remote_code=cfg.trust_remote_code or True,
        )
    if cfg.backend == "whisper":
        return WhisperAdapter(
            name=cfg.name,
            model_id=cfg.model_id,
            supports_pnc=cfg.supports_pnc,
            language=cfg.language,
            device=device,
            dtype=dtype,
        )
    if cfg.backend == "nemo_fastconformer":
        return NeMoFastConformerAdapter(
            name=cfg.name,
            model_id=cfg.model_id,
            supports_pnc=cfg.supports_pnc,
            language=cfg.language,
            device=device,
            dtype=dtype,
            nemo_filename=cfg.nemo_filename,
        )
    raise ValueError(f"Unsupported model backend: {cfg.backend}")
