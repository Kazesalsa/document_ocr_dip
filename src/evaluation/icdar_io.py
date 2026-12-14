"""Standard I/O utilities for ICDAR 2015, FUNSD, SROIE 2019, and OCR predictions (SV 2 — Phase 3)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

import numpy as np

from src.data_utils import (
    load_funsd_json_gt,
    load_icdar_style_gt,
    load_standard_split,
    order_quad_points,
    save_standard_gt,
)
from src.detectors.base import TextBox

_ALNUM_RE = re.compile(r"[^0-9a-zA-Z]+")


def normalize_text(
    text: str,
    case_sensitive: bool = False,
    alphanumeric_only: bool = True,
) -> str:
    """Normalize a word/line string for ICDAR-style OCR comparison."""
    cleaned = text.strip()
    if not case_sensitive:
        cleaned = cleaned.lower()
    if alphanumeric_only:
        cleaned = _ALNUM_RE.sub("", cleaned)
    else:
        cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def load_ground_truth(gt_path: str | Path, word_level: bool = True) -> list[TextBox]:
    """Load ground-truth TextBoxes from ICDAR `.txt` or FUNSD `.json`."""
    path = Path(gt_path)
    if path.suffix.lower() == ".json":
        return load_funsd_json_gt(path, word_level=word_level)
    return load_icdar_style_gt(path)


def load_dataset_split(split_dir: str | Path) -> list[tuple[str, Path, list[TextBox]]]:
    """Load a prepared dataset split containing `images/` and `gt/` subdirectories."""
    root = Path(split_dir)
    images_dir = root / "images"
    gt_dir = root / "gt"
    if not images_dir.exists() or not gt_dir.exists():
        raise FileNotFoundError(
            f"Split directory '{root}' must contain both 'images/' and 'gt/' folders."
        )
    return load_standard_split(images_dir, gt_dir)


def save_icdar_predictions(
    pred_path: str | Path,
    boxes: Sequence[TextBox],
    include_text: bool = True,
    include_score: bool = False,
) -> Path:
    """Save predicted boxes in ICDAR 2015 comma-separated 8-point format."""
    path = Path(pred_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for box in boxes:
            coords = order_quad_points(box.quad).reshape(-1)
            fields = [str(int(round(float(v)))) for v in coords]
            if include_score:
                fields.append(f"{float(box.det_score):.4f}")
            if include_text:
                label = box.text.replace("\n", " ").replace("\r", " ").strip()
                fields.append(label)
            f.write(",".join(fields) + "\n")
    return path


def load_icdar_predictions(
    pred_path: str | Path,
    has_score: bool = False,
) -> list[TextBox]:
    """Load predicted boxes from an ICDAR-formatted `.txt` file."""
    path = Path(pred_path)
    boxes: list[TextBox] = []
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            maxsplit = 9 if has_score else 8
            parts = line.split(",", maxsplit=maxsplit)
            if len(parts) < 8:
                continue
            try:
                coords = np.array([float(v) for v in parts[:8]], dtype=np.float32).reshape(4, 2)
            except ValueError:
                continue

            det_score = 1.0
            text = ""
            if has_score and len(parts) >= 9:
                try:
                    det_score = float(parts[8])
                except ValueError:
                    det_score = 1.0
                if len(parts) >= 10:
                    text = parts[9].strip()
            elif len(parts) >= 9:
                text = parts[8].strip()

            boxes.append(
                TextBox(
                    quad=order_quad_points(coords),
                    det_score=det_score,
                    text=text,
                    dont_care=False,
                )
            )
    return boxes


def save_json_summary(out_path: str | Path, payload: dict) -> Path:
    """Save evaluation summary metrics to formatted UTF-8 JSON."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            payload,
            f,
            ensure_ascii=False,
            indent=2,
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        )
    return path


__all__ = [
    "load_dataset_split",
    "load_ground_truth",
    "load_icdar_predictions",
    "normalize_text",
    "save_icdar_predictions",
    "save_json_summary",
    "save_standard_gt",
]
