"""Evaluation & ICDAR 2015 metrics package (SV 2 — Phase 3)."""

from src.evaluation.icdar_io import (
    load_dataset_split,
    load_ground_truth,
    load_icdar_predictions,
    normalize_text,
    save_icdar_predictions,
    save_json_summary,
)
from src.evaluation.metrics import (
    BoxMatch,
    CharacterConfusionResult,
    DatasetEvalSummary,
    SampleEvalResult,
    aggregate_evaluation,
    compute_cer,
    compute_character_confusion_matrix,
    compute_one_minus_ned,
    evaluate_sample,
    is_word_match,
    plot_confusion_matrix,
    polygon_area_precision,
    polygon_iou,
)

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
    "load_dataset_split",
    "load_ground_truth",
    "load_icdar_predictions",
    "normalize_text",
    "plot_confusion_matrix",
    "polygon_area_precision",
    "polygon_iou",
    "save_icdar_predictions",
    "save_json_summary",
]
