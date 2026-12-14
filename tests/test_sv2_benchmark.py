"""Unit tests for SV 2 Phase 4: Multi-config Benchmark & Error Analysis (`src/evaluation/run_benchmark.py`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detectors.base import TextBox
from src.evaluation.metrics import BoxMatch, SampleEvalResult
from src.evaluation.run_benchmark import (
    build_benchmark_configs,
    build_error_analysis_report,
    plot_benchmark_comparison,
    plot_error_analysis_grid,
    run_benchmark,
)


def _create_synthetic_split(root: Path, n_images: int = 2) -> Path:
    img_dir = root / "images"
    gt_dir = root / "gt"
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    words = [("OPEN", (60, 120)), ("COFFEE", (60, 220)), ("EXIT", (360, 120))]
    for idx in range(n_images):
        img = np.full((320, 640, 3), 240, dtype=np.uint8)
        gt_lines: list[str] = []
        for word, (x, y) in words:
            cv2.putText(img, word, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
            x1, y1, x2, y2 = x - 4, y - th - 4, x + tw + 4, y + 6
            gt_lines.append(f"{x1},{y1},{x2},{y1},{x2},{y2},{x1},{y2},{word}")
        stem = f"img_{idx + 1}"
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), img)
        (gt_dir / f"gt_{stem}.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")

    return root


def test_build_benchmark_configs_contains_five_standard_configs():
    specs = build_benchmark_configs(include_finetuned=False)
    expected = {
        "mser_tesseract",
        "east_tesseract",
        "east_crnn_onnx",
        "craft_tesseract",
        "craft_crnn_onnx",
    }
    assert set(specs.keys()) == expected
    assert specs["mser_tesseract"].config.dip.enable_clahe is False
    assert specs["craft_crnn_onnx"].config.dip.use_perspective_roi is True


def test_error_analysis_report_and_plots(tmp_path: Path):
    df = pd.DataFrame(
        [
            {"config": "mser_tesseract", "label": "MSER + Tess", "det_f1": 0.42, "e2e_f1": 0.25, "word_accuracy": 0.45, "cer": 0.40, "mean_fps": 4.2},
            {"config": "craft_crnn_onnx", "label": "CRAFT + CRNN", "det_f1": 0.81, "e2e_f1": 0.68, "word_accuracy": 0.78, "cer": 0.14, "mean_fps": 1.5},
        ]
    )
    comp_png = plot_benchmark_comparison(df, tmp_path / "comp.png", dpi=120)
    assert comp_png.exists() and comp_png.stat().st_size > 1000

    # Synthetic error analysis report + grid
    split_dir = _create_synthetic_split(tmp_path / "split", n_images=2)
    q = np.array([[56, 80], [200, 80], [200, 126], [56, 126]], dtype=np.float32)
    s1 = SampleEvalResult(
        image_id="img_1",
        det_tp=1,
        det_fp=0,
        det_fn=0,
        e2e_tp=1,
        matches=[BoxMatch(0, 0, 0.9, "OPEN", "OPEN", True, 0.0, 1.0)],
    )
    s2 = SampleEvalResult(
        image_id="img_2",
        det_tp=1,
        det_fp=2,
        det_fn=2,
        e2e_tp=0,
        matches=[BoxMatch(0, 0, 0.7, "0PEN", "OPEN", False, 0.25, 0.75)],
    )
    report = build_error_analysis_report([s1, s2], top_n=1)
    assert report["best_cases"][0]["image_id"] == "img_1"
    assert report["worst_cases"][0]["image_id"] == "img_2"

    dataset_lookup = {
        "img_1": (split_dir / "images" / "img_1.jpg", [TextBox(quad=q, text="OPEN")]),
        "img_2": (split_dir / "images" / "img_2.jpg", [TextBox(quad=q, text="OPEN")]),
    }
    pred_map = {
        "img_1": [TextBox(quad=q, text="OPEN")],
        "img_2": [TextBox(quad=q, text="0PEN")],
    }
    grid_png = plot_error_analysis_grid(
        error_report=report,
        dataset_lookup=dataset_lookup,
        pred_map=pred_map,
        result_lookup={"img_1": s1, "img_2": s2},
        out_path=tmp_path / "grid.png",
        dpi=120,
    )
    assert grid_png.exists() and grid_png.stat().st_size > 1000


def test_run_benchmark_end_to_end_smoke(tmp_path: Path):
    split_dir = _create_synthetic_split(tmp_path / "synthetic_icdar", n_images=2)
    out_dir = tmp_path / "outputs"

    artifacts = run_benchmark(
        split_dir=split_dir,
        output_dir=out_dir,
        config_keys=["east_crnn_onnx"],
        device="cpu",
        max_images=2,
        include_finetuned=False,
        dpi=120,
    )

    assert Path(artifacts["csv_path"]).exists()
    assert Path(artifacts["json_path"]).exists()
    assert Path(artifacts["comparison_fig"]).exists()
    assert Path(artifacts["confusion_matrix_fig"]).exists()
    assert Path(artifacts["error_grid_fig"]).exists()
    assert Path(artifacts["error_json"]).exists()

    summary_json = json.loads(Path(artifacts["json_path"]).read_text(encoding="utf-8"))
    assert summary_json["num_images"] == 2
    assert len(summary_json["results"]) == 1
    assert summary_json["results"][0]["config"] == "east_crnn_onnx"
    assert summary_json["results"][0]["mean_fps"] > 0.0
