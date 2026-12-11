from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import pytesseract
from rapidfuzz.distance import Levenshtein
from shapely.geometry import Polygon
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs import ICDAR15_DIR, OUTPUTS_DIR, TESSDATA_DIR
from src.data_utils import load_standard_split
from src.detectors.base import TextBox
from src.dip.roi_rectify import crop_axis_aligned_roi, prepare_roi_for_ocr, rectify_text_roi
from src.dip.spatial_filters import apply_clahe_lab, threshold_image


def normalize_word(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.strip().lower())


def _valid_poly(quad: np.ndarray) -> Polygon:
    poly = Polygon(np.asarray(quad, dtype=np.float64).reshape(-1, 2))
    return poly if poly.is_valid else poly.buffer(0)


def polygon_iou(quad_a: np.ndarray, quad_b: np.ndarray) -> float:
    pa = _valid_poly(quad_a)
    pb = _valid_poly(quad_b)
    if pa.is_empty or pb.is_empty or pa.area <= 0 or pb.area <= 0:
        return 0.0
    inter = pa.intersection(pb).area
    union = pa.area + pb.area - inter
    return float(inter / union) if union > 0 else 0.0


def eval_detection_f1(
    gt_by_img: dict[str, list[TextBox]],
    pred_by_img: dict[str, list[TextBox]],
    iou_thresh: float = 0.5,
) -> dict[str, float]:
    tp = fp = fn = 0
    for img_id, gts in gt_by_img.items():
        preds = sorted(pred_by_img.get(img_id, []), key=lambda b: b.det_score, reverse=True)
        valid_gt = [g for g in gts if not g.dont_care]
        dc_gt = [g for g in gts if g.dont_care]
        matched: set[int] = set()

        for pred in preds:
            best_iou, best_i = 0.0, -1
            for gi, gt in enumerate(valid_gt):
                if gi in matched:
                    continue
                iou = polygon_iou(pred.quad, gt.quad)
                if iou > best_iou:
                    best_iou, best_i = iou, gi
            if best_iou >= iou_thresh and best_i >= 0:
                matched.add(best_i)
                tp += 1
            else:
                p_poly = _valid_poly(pred.quad)
                in_dc = False
                if not p_poly.is_empty and p_poly.area > 0:
                    for dc in dc_gt:
                        dc_poly = _valid_poly(dc.quad)
                        if not dc_poly.is_empty and (p_poly.intersection(dc_poly).area / p_poly.area) > 0.5:
                            in_dc = True
                            break
                if not in_dc:
                    fp += 1
        fn += len(valid_gt) - len(matched)

    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = (2.0 * p * r) / max(1e-9, p + r)
    return {"precision": p, "recall": r, "f1": f1, "tp": float(tp), "fp": float(fp), "fn": float(fn)}


def eval_word_metrics(pairs: list[tuple[str, str]]) -> dict[str, float]:
    exact = edits = chars = valid = 0
    ned_sum = 0.0
    for gt_raw, pred_raw in pairs:
        gt = normalize_word(gt_raw)
        pred = normalize_word(pred_raw)
        if not gt:
            continue
        valid += 1
        d = Levenshtein.distance(gt, pred)
        if d == 0:
            exact += 1
        edits += d
        chars += len(gt)
        ned_sum += d / max(len(gt), len(pred), 1)
    n = max(1, valid)
    return {
        "word_acc": exact / n,
        "cer": edits / max(1, chars),
        "one_minus_ned": 1.0 - (ned_sum / n),
        "num_words": float(valid),
    }


def _tess_recognize(roi_gray: np.ndarray, lang: str = "eng") -> str:
    cfg = "--oem 3 --psm 7"
    if (TESSDATA_DIR / f"{lang}.traineddata").exists():
        cfg = f'--tessdata-dir "{TESSDATA_DIR}" {cfg}'
    return pytesseract.image_to_string(roi_gray, lang=lang, config=cfg).strip()


def run_roi_ablation(images_dir: Path, gt_dir: Path, limit: int, out_dir: Path) -> pd.DataFrame:
    records = load_standard_split(images_dir, gt_dir)[:limit]
    variants = [
        "A0_AxisCrop_Otsu",
        "A1_+4pt_Perspective_ROI",
        "A2_+Sauvola_AutoNeg",
        "A3_+LAB_CLAHE_Sharpen",
    ]

    pairs_by_var: dict[str, list[tuple[str, str]]] = {v: [] for v in variants}

    for _, img_path, boxes in tqdm(records, desc="Ablation images"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_clahe = apply_clahe_lab(img, clip_limit=2.0, tile_size=8)

        for box in boxes:
            if box.dont_care or len(normalize_word(box.text)) < 2:
                continue

            raw_crop = crop_axis_aligned_roi(img, box.quad, padding_ratio=0.0)
            a0_in = threshold_image(raw_crop, method="otsu")
            pairs_by_var["A0_AxisCrop_Otsu"].append((box.text, _tess_recognize(a0_in)))

            rect_raw = rectify_text_roi(img, box.quad, padding_ratio=0.08, min_height=32)
            a1_in = threshold_image(rect_raw, method="otsu")
            pairs_by_var["A1_+4pt_Perspective_ROI"].append((box.text, _tess_recognize(a1_in)))

            a2_in = prepare_roi_for_ocr(
                rect_raw, mode="tesseract", binarize="sauvola", auto_invert=True, adaptive_sharpen=False
            )
            pairs_by_var["A2_+Sauvola_AutoNeg"].append((box.text, _tess_recognize(a2_in)))

            rect_clahe = rectify_text_roi(img_clahe, box.quad, padding_ratio=0.08, min_height=32)
            a3_in = prepare_roi_for_ocr(
                rect_clahe, mode="tesseract", binarize="sauvola", auto_invert=True, adaptive_sharpen=True
            )
            pairs_by_var["A3_+LAB_CLAHE_Sharpen"].append((box.text, _tess_recognize(a3_in)))

    rows = []
    for v in variants:
        m = eval_word_metrics(pairs_by_var[v])
        rows.append(
            {
                "Variant": v,
                "Word_Acc_pct": round(m["word_acc"] * 100.0, 2),
                "One_Minus_NED_pct": round(m["one_minus_ned"] * 100.0, 2),
                "CER_pct": round(m["cer"] * 100.0, 2),
                "Num_Words": int(m["num_words"]),
            }
        )

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "ablation_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=300)
    plot_df = df.set_index("Variant")[["Word_Acc_pct", "One_Minus_NED_pct", "CER_pct"]]
    plot_df.plot(kind="bar", ax=ax, width=0.68, color=["#2ca02c", "#1f77b4", "#d62728"])
    ax.set_title("Ablation Study — Tác động từng bước Xử lý ảnh số (ICDAR 2015 Test)")
    ax.set_ylabel("Tỷ lệ (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.tick_params(axis="x", rotation=12)
    ax.legend(["Word Accuracy (%) ↑", "1 - NED (%) ↑", "CER (%) ↓"])
    plt.tight_layout()
    plt.savefig(out_dir / "fig_ablation_study.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", type=Path, default=ICDAR15_DIR / "test/images")
    parser.add_argument("--gt-dir", type=Path, default=ICDAR15_DIR / "test/gt")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "phase4_eval")
    args = parser.parse_args()

    df = run_roi_ablation(args.images_dir, args.gt_dir, args.limit, args.output_dir)
    print("\n=== ABLATION STUDY RESULTS ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
