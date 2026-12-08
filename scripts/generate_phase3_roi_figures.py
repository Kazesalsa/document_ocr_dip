from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs import ICDAR15_DIR, OUTPUTS_DIR
from src.data_utils import compute_quad_angle_deg, load_standard_split
from src.dip.roi_rectify import crop_axis_aligned_roi, prepare_roi_for_ocr, rectify_text_roi


def collect_skewed_words(limit: int = 4) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    records = load_standard_split(ICDAR15_DIR / "test/images", ICDAR15_DIR / "test/gt")
    candidates: list[tuple[float, str, np.ndarray, np.ndarray, float]] = []

    for _, img_path, boxes in records:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        for b in boxes:
            if b.dont_care or len(b.text) < 4 or b.area < 1500:
                continue
            angle = compute_quad_angle_deg(b.quad)
            if 10.0 <= abs(angle) <= 40.0:
                score = abs(angle) * np.log1p(b.area)
                candidates.append((score, b.text, img, b.quad, angle))
                break
        if len(candidates) >= limit * 4:
            break

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [(txt, im, quad, ang) for _, txt, im, quad, ang in candidates[:limit]]


def main() -> None:
    out_dir = OUTPUTS_DIR / "phase3_improvements"
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = collect_skewed_words(limit=4)
    if not samples:
        raise RuntimeError("No skewed word samples found in data/icdar2015/test.")

    fig, axes = plt.subplots(len(samples), 4, figsize=(14, 2.7 * len(samples)), dpi=300)
    col_titles = [
        "1. Crop thẳng gốc (Baseline)",
        "2. 4-pt Perspective Rectify (Cải tiến)",
        "3. Đầu vào CRNN (Adaptive Sharpen)",
        "4. Đầu vào Tesseract (Sauvola + Auto-Neg)",
    ]

    for row, (text, img, quad, angle) in enumerate(samples):
        raw_crop = crop_axis_aligned_roi(img, quad, padding_ratio=0.0)
        rect_crop = rectify_text_roi(img, quad, padding_ratio=0.08, min_height=48)
        crnn_in = prepare_roi_for_ocr(rect_crop, mode="crnn", adaptive_sharpen=True)
        tess_in = prepare_roi_for_ocr(rect_crop, mode="tesseract", binarize="sauvola", auto_invert=True)

        row_imgs = [raw_crop, rect_crop, crnn_in, tess_in]
        for col, im in enumerate(row_imgs):
            ax = axes[row, col]
            if im.ndim == 2:
                ax.imshow(im, cmap="gray")
            else:
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            if row == 0:
                ax.set_title(col_titles[col], fontsize=9.5)
            if col == 0:
                ax.set_ylabel(f'"{text}"\n({angle:+.1f}°)', fontsize=9, rotation=0, labelpad=48, va="center")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    out_path = out_dir / "fig_roi_rectify_comparison.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] Saved Phase 3 ROI comparison figure -> {out_path}")


if __name__ == "__main__":
    main()
