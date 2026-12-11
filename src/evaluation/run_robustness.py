from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
import pandas as pd
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs import FUNSD_DIR, ICDAR15_DIR, OUTPUTS_DIR, SROIE_DIR
from src.data_utils import load_standard_split
from src.detectors.base import TextBox
from src.detectors.mser_baseline import MSERDetector
from src.dip.spatial_filters import apply_clahe_lab
from src.evaluation.perturbations import (
    perturb_brightness_gamma,
    perturb_downscale,
    perturb_gaussian_noise,
    perturb_motion_blur,
    perturb_rotation,
)
from src.evaluation.run_ablation import eval_detection_f1


def evaluate_mser_cross_domain(limit_per_domain: int, out_dir: Path) -> pd.DataFrame:
    domains = [
        ("ICDAR 2015 (Biển hiệu)", ICDAR15_DIR / "test/images", ICDAR15_DIR / "test/gt"),
        ("FUNSD (Giấy tờ)", FUNSD_DIR / "test/images", FUNSD_DIR / "test/gt"),
        ("SROIE 2019 (Hóa đơn)", SROIE_DIR / "test/images", SROIE_DIR / "test/gt"),
    ]
    detector = MSERDetector()
    rows = []

    for name, img_dir, gt_dir in domains:
        if not img_dir.exists():
            continue
        recs = load_standard_split(img_dir, gt_dir)[:limit_per_domain]
        gt_map: dict[str, list[TextBox]] = {}
        pred_map: dict[str, list[TextBox]] = {}
        total_ms = 0.0

        for stem, img_path, boxes in tqdm(recs, desc=f"MSER {name}"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            gt_map[stem] = boxes
            res = detector.detect(apply_clahe_lab(img, 2.0, 8))
            pred_map[stem] = res.boxes
            total_ms += res.inference_ms

        m = eval_detection_f1(gt_map, pred_map, iou_thresh=0.5)
        avg_ms = total_ms / max(1, len(gt_map))
        rows.append(
            {
                "Domain": name,
                "Images": len(gt_map),
                "Precision_pct": round(m["precision"] * 100.0, 2),
                "Recall_pct": round(m["recall"] * 100.0, 2),
                "F1_pct": round(m["f1"] * 100.0, 2),
                "Avg_ms": round(avg_ms, 1),
                "FPS": round(1000.0 / max(1e-3, avg_ms), 2),
            }
        )

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "mser_cross_domain.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=300)
    df.set_index("Domain")[["Precision_pct", "Recall_pct", "F1_pct"]].plot(kind="bar", ax=ax, width=0.65)
    ax.set_title("MSER Classical DIP Baseline trên 3 miền dữ liệu (IoU >= 0.5)")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.tick_params(axis="x", rotation=10)
    ax.legend(["Precision (%)", "Recall (%)", "F1-Score (%)"])
    plt.tight_layout()
    plt.savefig(out_dir / "fig_mser_cross_domain.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return df


def run_stress_test(images_dir: Path, gt_dir: Path, limit: int, out_dir: Path) -> pd.DataFrame:
    recs = load_standard_split(images_dir, gt_dir)[:limit]
    detector = MSERDetector()

    scenarios = {
        "Gamma (Brightness)": [(0.5, "0.5"), (1.0, "1.0"), (1.8, "1.8"), (2.5, "2.5")],
        "Gaussian Noise (σ)": [(0, "0"), (15, "15"), (30, "30"), (45, "45")],
        "Motion Blur (k)": [(1, "1"), (5, "5"), (9, "9"), (13, "13")],
        "Rotation (deg)": [(0, "0°"), (10, "10°"), (20, "20°"), (35, "35°")],
        "Resolution (scale)": [(1.0, "100%"), (0.75, "75%"), (0.5, "50%"), (0.35, "35%")],
    }

    rows = []
    fig, axes = plt.subplots(1, len(scenarios), figsize=(18, 3.8), dpi=300)

    for ax, (sc_name, levels) in zip(axes, scenarios.items()):
        xs, raw_f1s, clahe_f1s = [], [], []
        for val, lbl in levels:
            gt_mod: dict[str, list[TextBox]] = {}
            pred_raw: dict[str, list[TextBox]] = {}
            pred_dip: dict[str, list[TextBox]] = {}

            for stem, img_path, gt_boxes in recs:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                cur_gt = gt_boxes
                if "Gamma" in sc_name:
                    mod = perturb_brightness_gamma(img, float(val))
                elif "Noise" in sc_name:
                    mod = perturb_gaussian_noise(img, float(val))
                elif "Blur" in sc_name:
                    mod = perturb_motion_blur(img, int(val))
                elif "Rotation" in sc_name:
                    mod, cur_gt = perturb_rotation(img, float(val), gt_boxes)
                else:
                    mod = perturb_downscale(img, float(val))

                gt_mod[stem] = cur_gt or []
                pred_raw[stem] = detector.detect(mod).boxes
                pred_dip[stem] = detector.detect(apply_clahe_lab(mod, 2.0, 8)).boxes

            m_raw = eval_detection_f1(gt_mod, pred_raw)
            m_dip = eval_detection_f1(gt_mod, pred_dip)
            xs.append(lbl)
            raw_f1s.append(m_raw["f1"] * 100.0)
            clahe_f1s.append(m_dip["f1"] * 100.0)
            rows.append(
                {
                    "Scenario": sc_name,
                    "Level": lbl,
                    "Raw_F1_pct": round(m_raw["f1"] * 100.0, 2),
                    "CLAHE_F1_pct": round(m_dip["f1"] * 100.0, 2),
                }
            )

        ax.plot(xs, raw_f1s, marker="o", label="Raw")
        ax.plot(xs, clahe_f1s, marker="s", label="+ LAB-CLAHE")
        ax.set_title(sc_name, fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Detection F1 (%)")
    plt.tight_layout()
    plt.savefig(out_dir / "fig_robustness_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "robustness_results.csv", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "phase4_eval")
    args = parser.parse_args()

    df_cross = evaluate_mser_cross_domain(args.limit, args.output_dir)
    print("\n=== MSER CROSS-DOMAIN BASELINE ===")
    print(df_cross.to_string(index=False))

    df_rob = run_stress_test(SROIE_DIR / "test/images", SROIE_DIR / "test/gt", min(20, args.limit), args.output_dir)
    print("\n=== ROBUSTNESS STRESS TEST (SROIE 2019) ===")
    print(df_rob.to_string(index=False))


if __name__ == "__main__":
    main()
