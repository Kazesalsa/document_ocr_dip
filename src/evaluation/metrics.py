"""Standard ICDAR 2015 Detection, Recognition, End-to-End Metrics & Character Confusion Matrix (SV 2 — Phase 3).

Implements Rubric 2.2 & 2.3:
- Polygon IoU (Shapely with self-intersection repair)
- ICDAR 2015 Detection Precision / Recall / F1 with `###` don't-care area-precision handling
- End-to-End Detection + Recognition Precision / Recall / F1
- Character Error Rate (CER), Word Accuracy, and 1 - Normalized Edit Distance (1 - NED)
- Character-level Confusion Matrix via Levenshtein editops + 300-DPI heatmap export
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import matplotlib
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from shapely.geometry import Polygon

from src.detectors.base import TextBox
from src.evaluation.icdar_io import normalize_text

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# ---------------------------------------------------------------------------
# Polygon Geometry Helpers
# ---------------------------------------------------------------------------
def _to_valid_polygon(quad: np.ndarray) -> Polygon:
    pts = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 3:
        return Polygon()
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly


def polygon_iou(quad_a: np.ndarray, quad_b: np.ndarray) -> float:
    """Compute Polygon Intersection-over-Union (IoU) in [0.0, 1.0]."""
    pa = _to_valid_polygon(quad_a)
    pb = _to_valid_polygon(quad_b)
    if pa.is_empty or pb.is_empty or pa.area <= 0.0 or pb.area <= 0.0:
        return 0.0
    inter = float(pa.intersection(pb).area)
    if inter <= 0.0:
        return 0.0
    union = float(pa.area + pb.area - inter)
    return inter / union if union > 0.0 else 0.0


def polygon_area_precision(pred_quad: np.ndarray, gt_quad: np.ndarray) -> float:
    """Fraction of `pred_quad` area covered by `gt_quad` (used for ICDAR `###` don't-care filtering)."""
    pa = _to_valid_polygon(pred_quad)
    pb = _to_valid_polygon(gt_quad)
    if pa.is_empty or pb.is_empty or pa.area <= 0.0 or pb.area <= 0.0:
        return 0.0
    inter = float(pa.intersection(pb).area)
    return inter / float(pa.area)


# ---------------------------------------------------------------------------
# Text Distance Metrics (CER, 1-NED, Word Accuracy)
# ---------------------------------------------------------------------------
def compute_cer(
    pred_text: str,
    gt_text: str,
    case_sensitive: bool = False,
    alphanumeric_only: bool = True,
) -> float:
    """Compute Character Error Rate = edit_distance(pred, gt) / len(gt)."""
    p = normalize_text(pred_text, case_sensitive=case_sensitive, alphanumeric_only=alphanumeric_only)
    g = normalize_text(gt_text, case_sensitive=case_sensitive, alphanumeric_only=alphanumeric_only)
    if not g:
        return 0.0 if not p else 1.0
    return float(Levenshtein.distance(p, g)) / float(len(g))


def compute_one_minus_ned(
    pred_text: str,
    gt_text: str,
    case_sensitive: bool = False,
    alphanumeric_only: bool = True,
) -> float:
    """Compute ICDAR 1 - Normalized Edit Distance = 1 - dist / max(len(pred), len(gt))."""
    p = normalize_text(pred_text, case_sensitive=case_sensitive, alphanumeric_only=alphanumeric_only)
    g = normalize_text(gt_text, case_sensitive=case_sensitive, alphanumeric_only=alphanumeric_only)
    denom = max(len(p), len(g))
    if denom == 0:
        return 1.0
    return 1.0 - (float(Levenshtein.distance(p, g)) / float(denom))


def is_word_match(
    pred_text: str,
    gt_text: str,
    case_sensitive: bool = False,
    alphanumeric_only: bool = True,
) -> bool:
    """Return True if normalized prediction matches normalized ground truth exactly."""
    p = normalize_text(pred_text, case_sensitive=case_sensitive, alphanumeric_only=alphanumeric_only)
    g = normalize_text(gt_text, case_sensitive=case_sensitive, alphanumeric_only=alphanumeric_only)
    return bool(g) and p == g


# ---------------------------------------------------------------------------
# ICDAR 2015 Sample & Dataset Evaluation
# ---------------------------------------------------------------------------
@dataclass
class BoxMatch:
    """A matched (pred, gt) pair from ICDAR polygon evaluation."""

    pred_idx: int
    gt_idx: int
    iou: float
    pred_text: str
    gt_text: str
    word_correct: bool
    cer: float
    one_minus_ned: float


@dataclass
class SampleEvalResult:
    """Evaluation breakdown for a single image."""

    image_id: str = ""
    det_tp: int = 0
    det_fp: int = 0
    det_fn: int = 0
    e2e_tp: int = 0
    ignored_preds: int = 0
    matches: list[BoxMatch] = field(default_factory=list)
    unmatched_pred_indices: list[int] = field(default_factory=list)
    unmatched_gt_indices: list[int] = field(default_factory=list)
    latency_ms: float = 0.0

    @property
    def det_precision(self) -> float:
        denom = self.det_tp + self.det_fp
        return self.det_tp / denom if denom > 0 else 0.0

    @property
    def det_recall(self) -> float:
        denom = self.det_tp + self.det_fn
        return self.det_tp / denom if denom > 0 else 0.0

    @property
    def det_f1(self) -> float:
        p, r = self.det_precision, self.det_recall
        return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


@dataclass
class DatasetEvalSummary:
    """Aggregated ICDAR 2015 Detection, Recognition, and End-to-End metrics across a dataset."""

    num_images: int = 0
    det_tp: int = 0
    det_fp: int = 0
    det_fn: int = 0
    det_precision: float = 0.0
    det_recall: float = 0.0
    det_f1: float = 0.0
    mean_iou: float = 0.0

    e2e_tp: int = 0
    e2e_precision: float = 0.0
    e2e_recall: float = 0.0
    e2e_f1: float = 0.0

    matched_words: int = 0
    word_accuracy: float = 0.0
    cer: float = 0.0
    one_minus_ned: float = 0.0

    mean_latency_ms: float = 0.0
    mean_fps: float = 0.0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "num_images": self.num_images,
            "det_tp": self.det_tp,
            "det_fp": self.det_fp,
            "det_fn": self.det_fn,
            "det_precision": round(self.det_precision, 4),
            "det_recall": round(self.det_recall, 4),
            "det_f1": round(self.det_f1, 4),
            "mean_iou": round(self.mean_iou, 4),
            "e2e_tp": self.e2e_tp,
            "e2e_precision": round(self.e2e_precision, 4),
            "e2e_recall": round(self.e2e_recall, 4),
            "e2e_f1": round(self.e2e_f1, 4),
            "matched_words": self.matched_words,
            "word_accuracy": round(self.word_accuracy, 4),
            "cer": round(self.cer, 4),
            "one_minus_ned": round(self.one_minus_ned, 4),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "mean_fps": round(self.mean_fps, 2),
        }


def evaluate_sample(
    pred_boxes: Sequence[TextBox],
    gt_boxes: Sequence[TextBox],
    iou_threshold: float = 0.5,
    dont_care_area_precision: float = 0.5,
    case_sensitive: bool = False,
    alphanumeric_only: bool = True,
    image_id: str = "",
    latency_ms: float = 0.0,
) -> SampleEvalResult:
    """Evaluate predictions against ground-truth boxes for a single image (ICDAR 2015 protocol)."""
    care_gt_indices = [i for i, b in enumerate(gt_boxes) if not b.dont_care]
    dont_care_indices = [i for i, b in enumerate(gt_boxes) if b.dont_care]

    # Step 1: Greedy 1-to-1 matching on valid (`care`) ground-truth boxes sorted by highest IoU
    candidates: list[tuple[float, int, int]] = []
    for pi, pb in enumerate(pred_boxes):
        for gi in care_gt_indices:
            iou = polygon_iou(pb.quad, gt_boxes[gi].quad)
            if iou >= iou_threshold:
                candidates.append((iou, pi, gi))
    candidates.sort(key=lambda item: item[0], reverse=True)

    matched_preds: set[int] = set()
    matched_gts: set[int] = set()
    matches: list[BoxMatch] = []
    e2e_tp = 0

    for iou, pi, gi in candidates:
        if pi in matched_preds or gi in matched_gts:
            continue
        matched_preds.add(pi)
        matched_gts.add(gi)

        p_txt = pred_boxes[pi].text
        g_txt = gt_boxes[gi].text
        word_ok = is_word_match(
            p_txt, g_txt, case_sensitive=case_sensitive, alphanumeric_only=alphanumeric_only
        )
        if word_ok:
            e2e_tp += 1
        matches.append(
            BoxMatch(
                pred_idx=pi,
                gt_idx=gi,
                iou=iou,
                pred_text=p_txt,
                gt_text=g_txt,
                word_correct=word_ok,
                cer=compute_cer(p_txt, g_txt, case_sensitive=case_sensitive, alphanumeric_only=alphanumeric_only),
                one_minus_ned=compute_one_minus_ned(
                    p_txt, g_txt, case_sensitive=case_sensitive, alphanumeric_only=alphanumeric_only
                ),
            )
        )

    # Step 2: Filter unmatched predictions overlapping `###` don't-care regions (ICDAR protocol)
    ignored_preds = 0
    unmatched_pred_indices: list[int] = []
    for pi, pb in enumerate(pred_boxes):
        if pi in matched_preds:
            continue
        is_ignored = any(
            polygon_area_precision(pb.quad, gt_boxes[dci].quad) > dont_care_area_precision
            for dci in dont_care_indices
        )
        if is_ignored:
            ignored_preds += 1
        else:
            unmatched_pred_indices.append(pi)

    unmatched_gt_indices = [gi for gi in care_gt_indices if gi not in matched_gts]

    return SampleEvalResult(
        image_id=image_id,
        det_tp=len(matches),
        det_fp=len(unmatched_pred_indices),
        det_fn=len(unmatched_gt_indices),
        e2e_tp=e2e_tp,
        ignored_preds=ignored_preds,
        matches=matches,
        unmatched_pred_indices=unmatched_pred_indices,
        unmatched_gt_indices=unmatched_gt_indices,
        latency_ms=latency_ms,
    )


def aggregate_evaluation(
    sample_results: Sequence[SampleEvalResult],
    case_sensitive: bool = False,
    alphanumeric_only: bool = True,
) -> DatasetEvalSummary:
    """Aggregate per-image `SampleEvalResult` objects into dataset-level ICDAR metrics."""
    if not sample_results:
        return DatasetEvalSummary()

    det_tp = sum(r.det_tp for r in sample_results)
    det_fp = sum(r.det_fp for r in sample_results)
    det_fn = sum(r.det_fn for r in sample_results)
    e2e_tp = sum(r.e2e_tp for r in sample_results)

    det_p = det_tp / (det_tp + det_fp) if (det_tp + det_fp) > 0 else 0.0
    det_r = det_tp / (det_tp + det_fn) if (det_tp + det_fn) > 0 else 0.0
    det_f1 = (2.0 * det_p * det_r / (det_p + det_r)) if (det_p + det_r) > 0 else 0.0

    # End-to-End uses total valid predicted boxes (det_tp + det_fp) and total care GT boxes (det_tp + det_fn)
    total_valid_preds = det_tp + det_fp
    total_care_gts = det_tp + det_fn
    e2e_p = e2e_tp / total_valid_preds if total_valid_preds > 0 else 0.0
    e2e_r = e2e_tp / total_care_gts if total_care_gts > 0 else 0.0
    e2e_f1 = (2.0 * e2e_p * e2e_r / (e2e_p + e2e_r)) if (e2e_p + e2e_r) > 0 else 0.0

    all_matches = [m for r in sample_results for m in r.matches]
    mean_iou = float(np.mean([m.iou for m in all_matches])) if all_matches else 0.0
    word_acc = (
        sum(1 for m in all_matches if m.word_correct) / len(all_matches)
        if all_matches
        else 0.0
    )
    mean_1_ned = float(np.mean([m.one_minus_ned for m in all_matches])) if all_matches else 0.0

    # Micro-averaged CER across all matched words
    total_edit_dist = 0
    total_gt_chars = 0
    for m in all_matches:
        p = normalize_text(m.pred_text, case_sensitive=case_sensitive, alphanumeric_only=alphanumeric_only)
        g = normalize_text(m.gt_text, case_sensitive=case_sensitive, alphanumeric_only=alphanumeric_only)
        total_edit_dist += int(Levenshtein.distance(p, g))
        total_gt_chars += len(g)
    micro_cer = (total_edit_dist / total_gt_chars) if total_gt_chars > 0 else 0.0

    latencies = [r.latency_ms for r in sample_results if r.latency_ms > 0.0]
    mean_lat = float(np.mean(latencies)) if latencies else 0.0
    mean_fps = (1000.0 / mean_lat) if mean_lat > 0.0 else 0.0

    return DatasetEvalSummary(
        num_images=len(sample_results),
        det_tp=det_tp,
        det_fp=det_fp,
        det_fn=det_fn,
        det_precision=det_p,
        det_recall=det_r,
        det_f1=det_f1,
        mean_iou=mean_iou,
        e2e_tp=e2e_tp,
        e2e_precision=e2e_p,
        e2e_recall=e2e_r,
        e2e_f1=e2e_f1,
        matched_words=len(all_matches),
        word_accuracy=word_acc,
        cer=micro_cer,
        one_minus_ned=mean_1_ned,
        mean_latency_ms=mean_lat,
        mean_fps=mean_fps,
    )


# ---------------------------------------------------------------------------
# Character Confusion Matrix (Rubric 2.3)
# ---------------------------------------------------------------------------
@dataclass
class CharacterConfusionResult:
    """Character-level substitution/deletion/insertion analysis."""

    matrix_df: pd.DataFrame
    top_confusions: list[tuple[str, str, int]]
    total_substitutions: int
    total_deletions: int
    total_insertions: int


def compute_character_confusion_matrix(
    word_pairs: Sequence[tuple[str, str]],
    case_sensitive: bool = False,
    alphanumeric_only: bool = True,
    top_k_chars: int = 20,
    top_k_pairs: int = 15,
) -> CharacterConfusionResult:
    """Build a character-level confusion matrix from `(gt_text, pred_text)` pairs using Levenshtein editops."""
    sub_counts: Counter[tuple[str, str]] = Counter()
    char_error_freq: Counter[str] = Counter()
    total_subs = 0
    total_dels = 0
    total_ins = 0

    for gt_raw, pred_raw in word_pairs:
        g = normalize_text(gt_raw, case_sensitive=case_sensitive, alphanumeric_only=alphanumeric_only)
        p = normalize_text(pred_raw, case_sensitive=case_sensitive, alphanumeric_only=alphanumeric_only)
        if not g and not p:
            continue
        for op in Levenshtein.editops(g, p):
            if op.tag == "replace":
                gc = g[op.src_pos]
                pc = p[op.dest_pos]
                sub_counts[(gc, pc)] += 1
                char_error_freq[gc] += 1
                char_error_freq[pc] += 1
                total_subs += 1
            elif op.tag == "delete":
                gc = g[op.src_pos]
                sub_counts[(gc, "<DEL>")] += 1
                char_error_freq[gc] += 1
                total_dels += 1
            elif op.tag == "insert":
                pc = p[op.dest_pos]
                sub_counts[("<INS>", pc)] += 1
                char_error_freq[pc] += 1
                total_ins += 1

    if not sub_counts:
        empty_df = pd.DataFrame(dtype=int)
        return CharacterConfusionResult(
            matrix_df=empty_df,
            top_confusions=[],
            total_substitutions=0,
            total_deletions=0,
            total_insertions=0,
        )

    # Select top_k_chars most error-prone characters for readable heatmap
    top_chars = [ch for ch, _ in char_error_freq.most_common(top_k_chars)]
    row_labels = list(top_chars)
    col_labels = list(top_chars)
    if total_ins > 0:
        row_labels.append("<INS>")
    if total_dels > 0:
        col_labels.append("<DEL>")

    df = pd.DataFrame(0, index=row_labels, columns=col_labels, dtype=int)
    for (gc, pc), cnt in sub_counts.items():
        if gc in df.index and pc in df.columns:
            df.loc[gc, pc] += cnt

    top_pairs = [(gc, pc, cnt) for (gc, pc), cnt in sub_counts.most_common(top_k_pairs)]
    return CharacterConfusionResult(
        matrix_df=df,
        top_confusions=top_pairs,
        total_substitutions=total_subs,
        total_deletions=total_dels,
        total_insertions=total_ins,
    )


def plot_confusion_matrix(
    result: CharacterConfusionResult,
    save_path: str | Path,
    title: str = "Character Confusion Matrix (Top OCR Confusions)",
    dpi: int = 300,
) -> Path:
    """Save a clean 300-DPI character confusion heatmap for the final report (Rubric 2.3 & 3.3)."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    df = result.matrix_df
    if df.empty:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No character confusions recorded (100% match)", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return out

    n_rows, n_cols = df.shape
    fig_w = max(7.0, n_cols * 0.48 + 2.0)
    fig_h = max(5.5, n_rows * 0.42 + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    vals = df.values.astype(float)
    im = ax.imshow(vals, cmap="YlOrRd", aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("Error Count", fontsize=10)

    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels(df.columns, fontsize=9, rotation=45, ha="right")
    ax.set_yticklabels(df.index, fontsize=9)
    ax.set_xlabel("Predicted Character", fontsize=11, fontweight="bold")
    ax.set_ylabel("Ground Truth Character", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    vmax = float(vals.max()) if vals.size > 0 else 1.0
    for i in range(n_rows):
        for j in range(n_cols):
            v = int(vals[i, j])
            if v > 0:
                txt_color = "white" if v > 0.55 * vmax else "black"
                ax.text(j, i, str(v), ha="center", va="center", color=txt_color, fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


__all__ = [
    "BoxMatch",
    "CharacterConfusionResult",
    "DatasetEvalSummary",
    "SampleEvalResult",
    "aggregate_evaluation",
    "compute_cer",
    "compute_character_confusion_matrix",
    "compute_one_minus_ned",
    "evaluate_sample",
    "is_word_match",
    "plot_confusion_matrix",
    "polygon_area_precision",
    "polygon_iou",
]
