from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Dict, List, Optional

import jiwer

from simak_benchmark.evaluation.normalizer import (
    extract_word_casing,
    normalize_no_pnc,
    normalize_pnc,
    split_words_with_trailing_punct,
)


@dataclass
class BenchmarkMetrics:
    num_samples: int
    wer_no_pnc: float
    cer_no_pnc: float
    wer_pnc: Optional[float] = None
    cer_pnc: Optional[float] = None
    punct_precision: Optional[float] = None
    punct_recall: Optional[float] = None
    punct_f1: Optional[float] = None
    case_accuracy: Optional[float] = None

    def to_dict(self) -> Dict[str, Optional[float]]:
        return asdict(self)


def _compute_aligned_punct_and_case(
    references: List[str], hypotheses: List[str]
) -> Dict[str, float]:
    """Compute word-aligned punctuation Precision/Recall/F1 and casing accuracy."""
    tp = fp = fn = 0
    case_matches = case_total = 0

    for ref, hyp in zip(references, hypotheses):
        ref_punct = split_words_with_trailing_punct(ref)
        hyp_punct = split_words_with_trailing_punct(hyp)
        ref_words = [w for w, _ in ref_punct]
        hyp_words = [w for w, _ in hyp_punct]

        matcher = SequenceMatcher(None, ref_words, hyp_words, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    r_mark = ref_punct[i][1]
                    h_mark = hyp_punct[j][1]
                    if r_mark and h_mark == r_mark:
                        tp += 1
                    elif r_mark and h_mark != r_mark:
                        fn += 1
                        if h_mark:
                            fp += 1
                    elif not r_mark and h_mark:
                        fp += 1
            elif tag == "replace":
                for i in range(i1, i2):
                    if ref_punct[i][1]:
                        fn += 1
                for j in range(j1, j2):
                    if hyp_punct[j][1]:
                        fp += 1
            elif tag == "delete":
                for i in range(i1, i2):
                    if ref_punct[i][1]:
                        fn += 1
            elif tag == "insert":
                for j in range(j1, j2):
                    if hyp_punct[j][1]:
                        fp += 1

        ref_case = extract_word_casing(ref)
        hyp_case = extract_word_casing(hyp)
        case_matcher = SequenceMatcher(
            None, [w for w, _ in ref_case], [w for w, _ in hyp_case], autojunk=False
        )
        for tag, i1, i2, j1, j2 in case_matcher.get_opcodes():
            if tag == "equal":
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    case_total += 1
                    if ref_case[i][1] == hyp_case[j][1]:
                        case_matches += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    case_acc = (case_matches / case_total) if case_total > 0 else 0.0
    return {
        "punct_precision": precision,
        "punct_recall": recall,
        "punct_f1": f1,
        "case_accuracy": case_acc,
    }


def compute_asr_metrics(
    references: List[str],
    hypotheses: List[str],
    evaluate_pnc: bool = True,
) -> BenchmarkMetrics:
    """Compute metrics."""
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Reference count ({len(references)}) != hypothesis count ({len(hypotheses)})"
        )

    refs_no_pnc: List[str] = []
    hyps_no_pnc: List[str] = []
    for ref, hyp in zip(references, hypotheses):
        r_norm = normalize_no_pnc(ref)
        h_norm = normalize_no_pnc(hyp)
        if r_norm:
            refs_no_pnc.append(r_norm)
            hyps_no_pnc.append(h_norm)

    if not refs_no_pnc:
        raise ValueError("No non-empty normalized reference transcripts available for scoring.")

    wer_no_pnc = float(jiwer.wer(refs_no_pnc, hyps_no_pnc))
    cer_no_pnc = float(jiwer.cer(refs_no_pnc, hyps_no_pnc))

    if not evaluate_pnc:
        return BenchmarkMetrics(
            num_samples=len(references),
            wer_no_pnc=wer_no_pnc,
            cer_no_pnc=cer_no_pnc,
        )

    refs_pnc: List[str] = []
    hyps_pnc: List[str] = []
    for ref, hyp in zip(references, hypotheses):
        r_pnc = normalize_pnc(ref)
        h_pnc = normalize_pnc(hyp)
        if r_pnc:
            refs_pnc.append(r_pnc)
            hyps_pnc.append(h_pnc)

    wer_pnc = float(jiwer.wer(refs_pnc, hyps_pnc))
    cer_pnc = float(jiwer.cer(refs_pnc, hyps_pnc))
    pnc_extra = _compute_aligned_punct_and_case(refs_pnc, hyps_pnc)

    return BenchmarkMetrics(
        num_samples=len(references),
        wer_no_pnc=wer_no_pnc,
        cer_no_pnc=cer_no_pnc,
        wer_pnc=wer_pnc,
        cer_pnc=cer_pnc,
        punct_precision=pnc_extra["punct_precision"],
        punct_recall=pnc_extra["punct_recall"],
        punct_f1=pnc_extra["punct_f1"],
        case_accuracy=pnc_extra["case_accuracy"],
    )
