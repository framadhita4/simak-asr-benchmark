"""Logging and Hugging Face download verbosity configuration."""

import logging
import os
import sys
from pathlib import Path


class _FlushingStreamHandler(logging.StreamHandler):
    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


def _load_dotenv_hf_token(dotenv_path: Path = Path(".env")) -> None:
    """Load `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` from `.env` if not already in env."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") and val:
            os.environ.setdefault(key, val)


def ensure_hf_auth(logger: logging.Logger) -> None:
    """Populate `HF_TOKEN` from `.env` or cached HF login and log auth status."""
    _load_dotenv_hf_token()
    if "HUGGING_FACE_HUB_TOKEN" in os.environ and "HF_TOKEN" not in os.environ:
        os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"]

    try:
        from huggingface_hub import get_token

        token = os.environ.get("HF_TOKEN") or get_token()
    except Exception:
        token = os.environ.get("HF_TOKEN")

    if token:
        os.environ.setdefault("HF_TOKEN", token)
        logger.info("Hugging Face Hub: authenticated via HF_TOKEN.")
    else:
        logger.warning(
            "Hugging Face Hub: unauthenticated (set HF_TOKEN, add it to .env, or run "
            "'hf auth login' for faster downloads and gated datasets)."
        )


def configure_logging(level: int = logging.INFO) -> None:
    """Configure unbuffered stdout logging and enable Hugging Face download progress/logs."""
    # Ensure Hugging Face hub / datasets progress bars are not suppressed.
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")

    root = logging.getLogger()
    if not any(isinstance(h, _FlushingStreamHandler) for h in root.handlers):
        handler = _FlushingStreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s | %(name)s | %(message)s", "%H:%M:%S")
        )
        root.addHandler(handler)
    root.setLevel(level)

    # Surface Hugging Face Hub, Datasets, and Transformers download logs.
    try:
        from huggingface_hub.utils import logging as hf_logging

        hf_logging.set_verbosity_info()
        hf_logging.enable_progress_bar()
    except Exception:
        pass

    try:
        from datasets.utils import logging as ds_logging

        ds_logging.set_verbosity_info()
        ds_logging.enable_progress_bar()
    except Exception:
        pass

    try:
        from transformers.utils import logging as tf_logging

        tf_logging.set_verbosity_info()
        tf_logging.enable_progress_bar()
    except Exception:
        pass


def get_logger(name: str) -> logging.Logger:
    """Return a module logger."""
    return logging.getLogger(name)
