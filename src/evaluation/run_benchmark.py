"""Phase 4 Benchmark & Error Analysis Suite (SV 2 — Rubric 2.2 & 2.3).

Evaluates 5+ OCR pipeline configurations on ICDAR 2015 Test (150 images):
  1. MSER + Tesseract (Classical baseline, no DIP)
  2. EAST + Tesseract (Fast DL detector + Tesseract + Hybrid DIP)
  3. EAST + CRNN (ONNX) (Fast end-to-end DL + Hybrid DIP)
  4. CRAFT + Tesseract (Oriented DL detector + Tesseract + Hybrid DIP)
  5. CRAFT + CRNN (ONNX) + HybridDIP (Proposed full pipeline)
  6. CRAFT + CRNN (Fine-tuned) + HybridDIP (Included automatically when weights/crnn_finetuned.pth exists)

Outputs:
  - outputs/benchmark_icdar2015.csv & .json
  - outputs/figures/fig_benchmark_comparison.png (300 DPI)
  - outputs/figures/fig_confusion_matrix.png (300 DPI)
  - outputs/figures/fig_error_analysis_grid.png (300 DPI)
  - outputs/error_analysis_cases.json
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import (  # noqa: E402
    DetectorConfig,
    DIPConfig,
    ICDAR15_DIR,
    OUTPUTS_DIR,
    PipelineConfig,
    RecognizerConfig,
    WEIGHTS_DIR,
)
from src.detectors.base import TextBox  # noqa: E402
from src.evaluation.icdar_io import (  # noqa: E402
    load_dataset_split,
    save_icdar_predictions,
    save_json_summary,
)
from src.evaluation.metrics import (  # noqa: E402
    DatasetEvalSummary,
    SampleEvalResult,
    aggregate_evaluation,
    compute_character_confusion_matrix,
    evaluate_sample,
    plot_confusion_matrix,
)
from src.pipeline import OCRPipeline  # noqa: E402


@dataclass
class BenchmarkSpec:
    """Definition of one benchmarked pipeline configuration."""

    key: str
    label: str
    config: PipelineConfig


def build_benchmark_configs(include_finetuned: bool = True) -> dict[str, BenchmarkSpec]:
    """Return the standard 5 (+ optional fine-tuned CRNN) benchmark configurations."""
    dip_off = DIPConfig(
        enable_doc_warp=False,
        enable_deskew=False,
        denoise_method="none",
        gamma=1.0,
        enable_clahe=False,
        enable_homomorphic=False,
        enable_sharpen=False,
        use_perspective_roi=False,
        tesseract_binarize="none",
        auto_invert_dark_bg=False,
    )
    dip_hybrid = DIPConfig(
        enable_doc_warp=False,
        enable_deskew=False,
        denoise_method="bilateral",
        gamma=1.0,
        enable_clahe=True,
        enable_homomorphic=False,
        enable_sharpen=False,
        use_perspective_roi=True,
        tesseract_binarize="sauvola",
        auto_invert_dark_bg=True,
    )

    specs: dict[str, BenchmarkSpec] = {
        "mser_tesseract": BenchmarkSpec(
            key="mser_tesseract",
            label="MSER + Tesseract (Baseline)",
            config=PipelineConfig(
                dip=dip_off,
                detector=DetectorConfig(name="mser"),
                recognizer=RecognizerConfig(name="tesseract", tesseract_lang="eng"),
            ),
        ),
        "east_tesseract": BenchmarkSpec(
            key="east_tesseract",
            label="EAST + Tesseract + DIP",
            config=PipelineConfig(
                dip=dip_hybrid,
                detector=DetectorConfig(name="east"),
                recognizer=RecognizerConfig(name="tesseract", tesseract_lang="eng"),
            ),
        ),
        "east_crnn_onnx": BenchmarkSpec(
            key="east_crnn_onnx",
            label="EAST + CRNN (ONNX) + DIP",
            config=PipelineConfig(
                dip=dip_hybrid,
                detector=DetectorConfig(name="east"),
                recognizer=RecognizerConfig(name="crnn_onnx"),
            ),
        ),
        "craft_tesseract": BenchmarkSpec(
            key="craft_tesseract",
            label="CRAFT + Tesseract + DIP",
            config=PipelineConfig(
                dip=dip_hybrid,
                detector=DetectorConfig(name="craft"),
                recognizer=RecognizerConfig(name="tesseract", tesseract_lang="eng"),
            ),
        ),
        "craft_crnn_onnx": BenchmarkSpec(
            key="craft_crnn_onnx",
            label="CRAFT + CRNN (ONNX) + HybridDIP",
            config=PipelineConfig(
                dip=dip_hybrid,
                detector=DetectorConfig(name="craft"),
                recognizer=RecognizerConfig(name="crnn_onnx"),
            ),
        ),
    }

    ft_weights = WEIGHTS_DIR / "crnn_finetuned.pth"
    if include_finetuned and ft_weights.exists():
        specs["craft_crnn_ft"] = BenchmarkSpec(
            key="craft_crnn_ft",
            label="CRAFT + CRNN (Fine-tuned) + HybridDIP",
            config=PipelineConfig(
                dip=dip_hybrid,
                detector=DetectorConfig(name="craft"),
                recognizer=RecognizerConfig(name="crnn_pytorch", crnn_pytorch_weights=ft_weights),
            ),
        )

    return specs


# ---------------------------------------------------------------------------
# Per-Configuration Evaluation
# ---------------------------------------------------------------------------
def evaluate_configuration(
    spec: BenchmarkSpec,
    dataset_split: Sequence[tuple[str, Path, list[TextBox]]],
    device: str = "cpu",
    iou_threshold: float = 0.5,
    save_preds_dir: Path | None = None,
) -> tuple[DatasetEvalSummary, list[SampleEvalResult], dict[str, list[TextBox]]]:
    """Run one OCRPipeline spec over `dataset_split` and return summary + per-image results."""
    spec.config.device = device
    pipeline = OCRPipeline(config=spec.config)
    sample_results: list[SampleEvalResult] = []
    pred_map: dict[str, list[TextBox]] = {}

    for image_id, img_path, gt_boxes in tqdm(dataset_split, desc=spec.key, leave=False):
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        t0 = time.perf_counter()
        res = pipeline.run(image, collect_rois=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latency_ms = float(
            res.timings_ms.get("total_ms")
            or res.timings_ms.get("total")
            or elapsed_ms
        )
        pred_map[image_id] = res.boxes

        if save_preds_dir is not None:
            save_icdar_predictions(
                save_preds_dir / f"res_{image_id}.txt",
                res.boxes,
                include_text=True,
                include_score=True,
            )

        sample_eval = evaluate_sample(
            pred_boxes=res.boxes,
            gt_boxes=gt_boxes,
            iou_threshold=iou_threshold,
            image_id=image_id,
            latency_ms=latency_ms,
        )
        sample_results.append(sample_eval)

    summary = aggregate_evaluation(sample_results)
    return summary, sample_results, pred_map


# ---------------------------------------------------------------------------
# Visualization & Error Analysis (Rubric 2.2, 2.3 & 3.3)
# ---------------------------------------------------------------------------
def plot_benchmark_comparison(
    df: pd.DataFrame,
    out_path: str | Path,
    dpi: int = 300,
) -> Path:
    """Save a 300-DPI dual-panel comparison chart of Det F1, E2E F1, Word Acc, and FPS."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    labels = df["label"].tolist()
    x = np.arange(len(labels))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.5, 1.0]})

    det_f1 = df["det_f1"].to_numpy() * 100.0
    e2e_f1 = df["e2e_f1"].to_numpy() * 100.0
    word_acc = df["word_accuracy"].to_numpy() * 100.0

    b1 = ax1.bar(x - width, det_f1, width, label="Detection F1 (%)", color="#2563EB")
    b2 = ax1.bar(x, e2e_f1, width, label="End-to-End F1 (%)", color="#16A34A")
    b3 = ax1.bar(x + width, word_acc, width, label="Word Accuracy (%)", color="#F59E0B")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylim(0, min(105.0, max(15.0, float(np.max([det_f1, e2e_f1, word_acc])) + 15.0)))
    ax1.set_ylabel("Score (%)")
    ax1.set_title("ICDAR 2015 Benchmark: Detection vs End-to-End Quality", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel 2: FPS throughput
    fps_vals = df["mean_fps"].to_numpy()
    y_pos = np.arange(len(labels))
    colors = plt.cm.viridis(np.linspace(0.25, 0.85, len(labels)))
    bars_fps = ax2.barh(y_pos, fps_vals, color=colors)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Throughput (FPS)")
    ax2.set_title("Inference Speed (FPS)", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, cer_val in zip(bars_fps, df["cer"].to_numpy()):
        w = bar.get_width()
        ax2.text(
            w + max(0.05, float(np.max(fps_vals)) * 0.02),
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f} FPS (CER={cer_val * 100:.1f}%)",
            va="center",
            fontsize=8,
        )
    ax2.set_xlim(0, max(1.0, float(np.max(fps_vals)) * 1.45))

    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _classify_error_cause(res: SampleEvalResult) -> str:
    """Assign a human-readable primary error cause for Rubric 2.3 qualitative analysis."""
    n_care = res.det_tp + res.det_fn
    if n_care == 0 and res.det_fp == 0:
        return "No care GT boxes"
    if res.det_fn > res.det_tp:
        return "Missed small / blurry / low-contrast text (High FN)"
    if res.det_fp > max(1, res.det_tp):
        return "Background texture false positives (High FP)"
    if res.det_tp > 0 and res.e2e_tp < res.det_tp:
        return "Character confusion / OCR mismatch (CER)"
    return "Accurate detection & recognition"


def build_error_analysis_report(
    sample_results: Sequence[SampleEvalResult],
    top_n: int = 3,
) -> dict:
    """Rank images into best-performing and worst-performing cases with error cause tags."""
    scored: list[dict] = []
    for r in sample_results:
        n_care = r.det_tp + r.det_fn
        n_valid_pred = r.det_tp + r.det_fp
        det_p = r.det_tp / n_valid_pred if n_valid_pred > 0 else 0.0
        det_r = r.det_tp / n_care if n_care > 0 else 0.0
        det_f1 = (2 * det_p * det_r / (det_p + det_r)) if (det_p + det_r) > 0 else 0.0
        e2e_p = r.e2e_tp / n_valid_pred if n_valid_pred > 0 else 0.0
        e2e_r = r.e2e_tp / n_care if n_care > 0 else 0.0
        e2e_f1 = (2 * e2e_p * e2e_r / (e2e_p + e2e_r)) if (e2e_p + e2e_r) > 0 else 0.0
        word_acc = r.e2e_tp / r.det_tp if r.det_tp > 0 else 0.0

        mismatches = [
            {"gt": m.gt_text, "pred": m.pred_text, "iou": round(m.iou, 3), "cer": round(m.cer, 3)}
            for m in r.matches
            if not m.word_correct
        ]
        scored.append(
            {
                "image_id": r.image_id,
                "num_care_gt": n_care,
                "det_tp": r.det_tp,
                "det_fp": r.det_fp,
                "det_fn": r.det_fn,
                "e2e_tp": r.e2e_tp,
                "det_f1": round(det_f1, 4),
                "e2e_f1": round(e2e_f1, 4),
                "word_acc": round(word_acc, 4),
                "cause": _classify_error_cause(r),
                "mismatches": mismatches[:8],
            }
        )

    # Prefer images with at least 1 care GT box
    non_empty = [s for s in scored if s["num_care_gt"] > 0] or scored
    best_cases = sorted(
        non_empty,
        key=lambda s: (s["e2e_f1"], s["det_f1"], s["num_care_gt"]),
        reverse=True,
    )[:top_n]

    best_ids = {c["image_id"] for c in best_cases}
    remaining_for_worst = [s for s in non_empty if s["image_id"] not in best_ids] or non_empty
    worst_cases = sorted(
        remaining_for_worst,
        key=lambda s: (s["e2e_f1"], s["det_f1"], -(s["det_fn"] + s["det_fp"])),
    )[:top_n]

    return {
        "total_images": len(scored),
        "best_cases": best_cases,
        "worst_cases": worst_cases,
    }


def _draw_gt_vs_pred_overlay(
    image_bgr: np.ndarray,
    gt_boxes: Sequence[TextBox],
    pred_boxes: Sequence[TextBox],
    sample_res: SampleEvalResult,
) -> np.ndarray:
    """Draw GT boxes (green) and Pred boxes (blue=correct word, red=wrong/FP) on image."""
    vis = image_bgr.copy()
    correct_pred_idx = {m.pred_idx for m in sample_res.matches if m.word_correct}

    for gb in gt_boxes:
        pts = np.round(gb.quad).astype(np.int32).reshape((-1, 1, 2))
        color = (160, 160, 160) if gb.dont_care else (40, 200, 40)
        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2)

    for pi, pb in enumerate(pred_boxes):
        pts = np.round(pb.quad).astype(np.int32).reshape((-1, 1, 2))
        color = (230, 120, 20) if pi in correct_pred_idx else (40, 40, 235)
        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2)
        if pb.text:
            x, y = int(pts[0, 0, 0]), max(14, int(pts[0, 0, 1]) - 4)
            cv2.putText(vis, pb.text[:18], (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def plot_error_analysis_grid(
    error_report: dict,
    dataset_lookup: dict[str, tuple[Path, list[TextBox]]],
    pred_map: dict[str, list[TextBox]],
    result_lookup: dict[str, SampleEvalResult],
    out_path: str | Path,
    dpi: int = 300,
) -> Path:
    """Render a 300-DPI 2xN grid: Top row = Best Correct cases, Bottom row = Worst Failure cases."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    best_cases = error_report.get("best_cases", [])
    worst_cases = error_report.get("worst_cases", [])
    ncols = max(1, len(best_cases), len(worst_cases))

    fig, axes = plt.subplots(2, ncols, figsize=(5.2 * ncols, 8.2))
    if ncols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    rows = [
        ("CORRECT / HIGH-ACCURACY", best_cases, "#15803D"),
        ("FAILURE / ERROR ANALYSIS", worst_cases, "#B91C1C"),
    ]

    for row_idx, (row_tag, cases, title_color) in enumerate(rows):
        for col_idx in range(ncols):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx >= len(cases):
                continue
            case = cases[col_idx]
            img_id = case["image_id"]
            if img_id not in dataset_lookup:
                continue
            img_path, gt_boxes = dataset_lookup[img_id]
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            overlay = _draw_gt_vs_pred_overlay(
                img,
                gt_boxes,
                pred_map.get(img_id, []),
                result_lookup[img_id],
            )
            ax.imshow(overlay)
            ax.set_title(
                f"[{row_tag}] {img_id}\n"
                f"Det F1={case['det_f1'] * 100:.1f}% | E2E F1={case['e2e_f1'] * 100:.1f}% | "
                f"TP={case['det_tp']} FP={case['det_fp']} FN={case['det_fn']}\n"
                f"{case['cause']}",
                fontsize=8.5,
                color=title_color,
                pad=4,
            )

    fig.suptitle(
        "Qualitative Error Analysis (Green=GT, Blue=Correct Pred, Red=Wrong/FP)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# End-to-End Benchmark Runner
# ---------------------------------------------------------------------------
def run_benchmark(
    split_dir: Path = ICDAR15_DIR / "test",
    output_dir: Path = OUTPUTS_DIR,
    config_keys: Sequence[str] | None = None,
    device: str = "cpu",
    max_images: int | None = None,
    iou_threshold: float = 0.5,
    include_finetuned: bool = True,
    primary_error_config: str | None = None,
    dpi: int = 300,
) -> dict:
    """Execute the Phase 4 multi-configuration benchmark and export all tables & 300-DPI figures."""
    dataset_split = load_dataset_split(split_dir)
    if max_images is not None and max_images > 0:
        dataset_split = dataset_split[:max_images]
    if not dataset_split:
        raise ValueError(f"No test images found under {split_dir}")

    all_specs = build_benchmark_configs(include_finetuned=include_finetuned)
    selected_keys = list(config_keys) if config_keys else list(all_specs.keys())
    unknown = [k for k in selected_keys if k not in all_specs]
    if unknown:
        raise ValueError(f"Unknown config keys: {unknown}. Available: {list(all_specs.keys())}")

    out_root = Path(output_dir)
    fig_dir = out_root / "figures"
    preds_root = out_root / "predictions"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    all_sample_results: dict[str, list[SampleEvalResult]] = {}
    all_pred_maps: dict[str, dict[str, list[TextBox]]] = {}

    for key in selected_keys:
        spec = all_specs[key]
        print(f"[Benchmark] Running '{spec.label}' on {len(dataset_split)} images (device={device})...")
        summary, sample_results, pred_map = evaluate_configuration(
            spec=spec,
            dataset_split=dataset_split,
            device=device,
            iou_threshold=iou_threshold,
            save_preds_dir=preds_root / key,
        )
        row = {"config": spec.key, "label": spec.label, **summary.to_dict()}
        rows.append(row)
        all_sample_results[key] = sample_results
        all_pred_maps[key] = pred_map
        print(
            f"  -> Det F1={summary.det_f1 * 100:.2f}% | E2E F1={summary.e2e_f1 * 100:.2f}% | "
            f"Word Acc={summary.word_accuracy * 100:.2f}% | CER={summary.cer * 100:.2f}% | "
            f"FPS={summary.mean_fps:.2f}"
        )

    df = pd.DataFrame(rows)
    csv_path = out_root / "benchmark_icdar2015.csv"
    json_path = out_root / "benchmark_icdar2015.json"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    save_json_summary(json_path, {"split_dir": str(split_dir), "num_images": len(dataset_split), "results": rows})

    comp_fig_path = plot_benchmark_comparison(df, fig_dir / "fig_benchmark_comparison.png", dpi=dpi)

    # Pick primary configuration for Confusion Matrix & Qualitative Error Analysis (Rubric 2.3)
    if primary_error_config and primary_error_config in all_sample_results:
        primary_key = primary_error_config
    elif "craft_crnn_onnx" in all_sample_results:
        primary_key = "craft_crnn_onnx"
    elif "craft_crnn_ft" in all_sample_results:
        primary_key = "craft_crnn_ft"
    else:
        primary_key = selected_keys[-1]

    primary_samples = all_sample_results[primary_key]
    word_pairs = [(m.gt_text, m.pred_text) for s in primary_samples for m in s.matches]
    cm = compute_character_confusion_matrix(word_pairs, case_sensitive=False, top_k_chars=20, top_k_pairs=15)
    cm_fig_path = plot_confusion_matrix(
        cm,
        fig_dir / "fig_confusion_matrix.png",
        title=f"Character Confusion Matrix — {all_specs[primary_key].label}",
        dpi=dpi,
    )

    error_report = build_error_analysis_report(primary_samples, top_n=3)
    error_report["primary_config"] = primary_key
    error_report["top_char_confusions"] = [
        {"gt_char": g, "pred_char": p, "count": int(c)} for g, p, c in cm.top_confusions
    ]
    error_json_path = save_json_summary(out_root / "error_analysis_cases.json", error_report)

    dataset_lookup = {img_id: (img_path, gt_boxes) for img_id, img_path, gt_boxes in dataset_split}
    result_lookup = {r.image_id: r for r in primary_samples}
    error_grid_path = plot_error_analysis_grid(
        error_report=error_report,
        dataset_lookup=dataset_lookup,
        pred_map=all_pred_maps[primary_key],
        result_lookup=result_lookup,
        out_path=fig_dir / "fig_error_analysis_grid.png",
        dpi=dpi,
    )

    return {
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "comparison_fig": str(comp_fig_path),
        "confusion_matrix_fig": str(cm_fig_path),
        "error_grid_fig": str(error_grid_path),
        "error_json": str(error_json_path),
        "primary_config": primary_key,
        "summary_rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 ICDAR 2015 OCR Benchmark & Error Analysis (SV 2).")
    parser.add_argument("--split-dir", type=Path, default=ICDAR15_DIR / "test")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help="Subset of configs: mser_tesseract east_tesseract east_crnn_onnx craft_tesseract craft_crnn_onnx craft_crnn_ft",
    )
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--max-images", type=int, default=None, help="Limit images for fast smoke benchmark")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--no-finetuned", action="store_true", help="Exclude craft_crnn_ft even if weights exist")
    parser.add_argument("--primary-error-config", type=str, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    artifacts = run_benchmark(
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        config_keys=args.configs,
        device=args.device,
        max_images=args.max_images,
        iou_threshold=args.iou_threshold,
        include_finetuned=not args.no_finetuned,
        primary_error_config=args.primary_error_config,
        dpi=args.dpi,
    )
    print("\n[Benchmark Complete] Generated artifacts:")
    for k, v in artifacts.items():
        if k != "summary_rows":
            print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()
