import re
import unicodedata
from typing import List, Tuple

_SMART_PUNCT_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
    }
)
_BRACKETED_TAG_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_WHITESPACE_RE = re.compile(r"\s+")
_TRACKED_PUNCT_SET = {".", ",", "?", "!"}


def _clean_common(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_SMART_PUNCT_MAP)
    text = _BRACKETED_TAG_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_pnc(text: str) -> str:
    """Normalize text (With PnC): preserve case and punctuation, tidy spacing."""
    cleaned = _clean_common(text)
    # Remove spaces directly before standard sentence punctuation.
    cleaned = re.sub(r"\s+([.,?!:;])", r"\1", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_no_pnc(text: str) -> str:
    """Normalize text (Without PnC): lowercase and replace punctuation with spaces."""
    cleaned = _clean_common(text).lower()
    # Replace punctuation/symbol characters with spaces while keeping letters/numbers.
    chars = [
        ch if (unicodedata.category(ch)[0] in ("L", "N") or ch == " ") else " "
        for ch in cleaned
    ]
    return _WHITESPACE_RE.sub(" ", "".join(chars)).strip()


def split_words_with_trailing_punct(text: str) -> List[Tuple[str, str]]:
    """Split PnC text into `(lowercase_bare_word, trailing_punct)` pairs for aligned PnC eval."""
    normalized = normalize_pnc(text)
    if not normalized:
        return []

    tokens: List[Tuple[str, str]] = []
    for raw_tok in normalized.split(" "):
        trailing = ""
        core = raw_tok
        while core and core[-1] in _TRACKED_PUNCT_SET:
            trailing = core[-1] + trailing
            core = core[:-1]
        # Keep only primary trailing mark (e.g. '.' from '...')
        mark = trailing[0] if trailing and trailing[0] in _TRACKED_PUNCT_SET else ""
        bare = normalize_no_pnc(core)
        if bare:
            # Handle hyphenated tokens that split into multiple bare words
            parts = bare.split(" ")
            for i, part in enumerate(parts):
                tokens.append((part, mark if i == len(parts) - 1 else ""))
    return tokens


def extract_word_casing(text: str) -> List[Tuple[str, str]]:
    """Split PnC text into `(lowercase_bare_word, original_cased_word)` pairs."""
    normalized = normalize_pnc(text)
    if not normalized:
        return []

    tokens: List[Tuple[str, str]] = []
    for raw_tok in normalized.split(" "):
        stripped = "".join(
            ch for ch in raw_tok if unicodedata.category(ch)[0] in ("L", "N") or ch == "-"
        )
        for part in stripped.split("-"):
            if part:
                tokens.append((part.lower(), part))
    return tokens
