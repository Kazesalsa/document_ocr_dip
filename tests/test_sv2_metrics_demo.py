"""Unit tests for SV 2 Phase 3: ICDAR 2015 I/O, Evaluation Metrics, Confusion Matrix, and Streamlit App helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as demo_app
from src.detectors.base import TextBox
from src.evaluation.icdar_io import (
    load_dataset_split,
    load_ground_truth,
    load_icdar_predictions,
    normalize_text,
    save_icdar_predictions,
    save_json_summary,
)
from src.evaluation.metrics import (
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
from src.pipeline import PipelineResult


def _make_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    text: str = "",
    det_score: float = 0.95,
    rec_score: float = 0.9,
    dont_care: bool = False,
) -> TextBox:
    quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    return TextBox(
        quad=quad,
        det_score=det_score,
        text=text,
        rec_score=rec_score,
        dont_care=dont_care,
    )


# ---------------------------------------------------------------------------
# 1. ICDAR I/O Tests
# ---------------------------------------------------------------------------
class TestIcdarIO:
    def test_normalize_text(self):
        assert normalize_text("  Hello, World!  ") == "helloworld"
        assert normalize_text("  Hello,   World!  ", alphanumeric_only=False) == "hello, world!"
        assert normalize_text("ABC", case_sensitive=True) == "ABC"

    def test_save_and_load_predictions_roundtrip(self, tmp_path: Path):
        out_path = tmp_path / "res_img_1.txt"
        preds = [
            _make_box(10, 20, 110, 60, text="COFFEE", det_score=0.92),
            _make_box(120, 20, 220, 60, text="SHOP, INC", det_score=0.81),
        ]
        save_icdar_predictions(out_path, preds, include_score=True)
        loaded = load_icdar_predictions(out_path, has_score=True)
        assert len(loaded) == 2
        assert loaded[0].text == "COFFEE"
        assert pytest.approx(loaded[0].det_score, rel=1e-3) == 0.92
        assert loaded[1].text == "SHOP, INC"
        assert loaded[1].quad.shape == (4, 2)

        # Without score
        out_no_score = tmp_path / "res_img_2.txt"
        save_icdar_predictions(out_no_score, preds, include_score=False)
        loaded_no_score = load_icdar_predictions(out_no_score, has_score=False)
        assert len(loaded_no_score) == 2
        assert loaded_no_score[0].text == "COFFEE"

    def test_load_ground_truth_icdar_txt_with_dont_care(self, tmp_path: Path):
        gt_path = tmp_path / "gt_img_1.txt"
        gt_path.write_text(
            "\ufeff10,20,100,20,100,50,10,50,OPEN\n"
            "110,20,200,20,200,50,110,50,###\n"
            "10,60,150,60,150,90,10,90,HELLO, WORLD\n",
            encoding="utf-8",
        )
        boxes = load_ground_truth(gt_path)
        assert len(boxes) == 3
        assert boxes[0].text == "OPEN" and not boxes[0].dont_care
        assert boxes[1].dont_care is True
        assert boxes[2].text == "HELLO, WORLD" and not boxes[2].dont_care

    def test_load_ground_truth_funsd_json(self, tmp_path: Path):
        funsd_path = tmp_path / "doc_1.json"
        payload = {
            "form": [
                {
                    "id": 0,
                    "text": "Invoice Total",
                    "box": [10, 10, 200, 40],
                    "words": [
                        {"text": "Invoice", "box": [10, 10, 100, 40]},
                        {"text": "Total", "box": [110, 10, 200, 40]},
                        {"text": "", "box": [210, 10, 220, 40]},
                    ],
                }
            ]
        }
        funsd_path.write_text(json.dumps(payload), encoding="utf-8")
        boxes = load_ground_truth(funsd_path)
        assert len(boxes) == 2
        assert [b.text for b in boxes] == ["Invoice", "Total"]

    def test_load_dataset_split_and_save_json(self, tmp_path: Path):
        img_dir = tmp_path / "images"
        gt_dir = tmp_path / "gt"
        img_dir.mkdir()
        gt_dir.mkdir()

        sample_img = np.full((64, 128, 3), 255, dtype=np.uint8)
        cv2.imwrite(str(img_dir / "img_1.jpg"), sample_img)
        (gt_dir / "gt_img_1.txt").write_text("0,0,50,0,50,20,0,20,TEST\n", encoding="utf-8")

        split = load_dataset_split(tmp_path)
        assert len(split) == 1
        assert split[0][0] == "img_1"
        assert len(split[0][2]) == 1 and split[0][2][0].text == "TEST"

        summary_path = tmp_path / "out" / "summary.json"
        save_json_summary(summary_path, {"det_f1": np.float64(0.85), "count": np.int64(1)})
        loaded_json = json.loads(summary_path.read_text(encoding="utf-8"))
        assert loaded_json["det_f1"] == pytest.approx(0.85)
        assert loaded_json["count"] == 1


# ---------------------------------------------------------------------------
# 2. Metrics & Character Confusion Matrix Tests
# ---------------------------------------------------------------------------
class TestMetrics:
    def test_polygon_iou_and_bowtie_repair(self):
        q1 = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], dtype=np.float32)
        q2 = np.array([[50, 0], [150, 0], [150, 50], [50, 50]], dtype=np.float32)
        q_disjoint = np.array([[200, 200], [300, 200], [300, 250], [200, 250]], dtype=np.float32)
        # Self-intersecting bowtie ordering of q1: must not raise TopologicalError
        q_bowtie = np.array([[0, 0], [100, 50], [100, 0], [0, 50]], dtype=np.float32)

        assert polygon_iou(q1, q1) == pytest.approx(1.0, abs=1e-4)
        # Intersection = 50*50=2500, Union = 5000+5000-2500=7500 -> 1/3
        assert polygon_iou(q1, q2) == pytest.approx(1.0 / 3.0, abs=1e-3)
        assert polygon_iou(q1, q_disjoint) == pytest.approx(0.0)
        assert 0.0 <= polygon_iou(q_bowtie, q1) <= 1.0
        assert polygon_area_precision(q1, q2) == pytest.approx(0.5, abs=1e-3)

    def test_cer_ned_and_word_match(self):
        assert compute_cer("HELLO", "HELLO") == 0.0
        assert compute_one_minus_ned("HELLO", "HELLO") == 1.0
        # 1 substitution out of 5 chars -> CER = 0.2, 1-NED = 0.8
        assert compute_cer("HELLO", "HALLO") == pytest.approx(0.2)
        assert compute_one_minus_ned("HELLO", "HALLO") == pytest.approx(0.8)
        assert is_word_match("Open!", "open")
        assert not is_word_match("Open", "Close")

    def test_evaluate_sample_dont_care_filtering_and_e2e(self):
        gts = [
            _make_box(0, 0, 100, 40, text="OPEN"),
            _make_box(0, 60, 100, 100, text="COFFEE"),
            _make_box(0, 120, 100, 160, text="###", dont_care=True),
        ]
        preds = [
            # Exact match for OPEN (Det TP + E2E TP)
            _make_box(2, 0, 98, 40, text="open"),
            # Spatial match for COFFEE but wrong OCR text (Det TP, E2E FP/wrong)
            _make_box(0, 60, 100, 100, text="C0FFEE"),
            # Overlaps ### don't-care region -> must be ignored, NOT counted as FP!
            _make_box(5, 122, 95, 158, text="BLURRY"),
            # Genuine False Positive
            _make_box(200, 200, 280, 240, text="NOISE"),
        ]

        res = evaluate_sample(
            pred_boxes=preds,
            gt_boxes=gts,
            iou_threshold=0.5,
            image_id="img_1",
            latency_ms=50.0,
        )
        assert res.ignored_preds == 1
        assert res.det_tp == 2
        assert res.det_fp == 1
        assert res.det_fn == 0
        assert res.e2e_tp == 1  # only OPEN matched both spatially and textually

        summary = aggregate_evaluation([res])
        assert summary.num_images == 1
        assert summary.det_precision == pytest.approx(2 / 3, abs=1e-4)
        assert summary.det_recall == pytest.approx(1.0, abs=1e-4)
        assert summary.e2e_precision == pytest.approx(1 / 3, abs=1e-4)
        assert summary.e2e_recall == pytest.approx(0.5, abs=1e-4)
        assert summary.word_accuracy == pytest.approx(0.5, abs=1e-4)
        assert summary.mean_fps == pytest.approx(20.0, abs=1e-2)
        assert 0.0 < summary.cer < 0.2

    def test_character_confusion_matrix_and_plot(self, tmp_path: Path):
        pairs = [
            ("OPEN 01", "OPEN O1"),  # 0 -> o
            ("100", "l00"),          # 1 -> l
            ("CAT", "CA"),           # t -> <DEL>
            ("DOG", "DOGS"),         # <INS> -> s
        ]
        cm = compute_character_confusion_matrix(pairs, case_sensitive=False, top_k_chars=10)
        assert cm.total_substitutions == 2
        assert cm.total_deletions == 1
        assert cm.total_insertions == 1
        assert not cm.matrix_df.empty
        pair_dict = {(g, p): c for g, p, c in cm.top_confusions}
        assert pair_dict.get(("0", "o"), 0) == 1
        assert pair_dict.get(("1", "l"), 0) == 1

        out_png = tmp_path / "confusion_matrix.png"
        saved = plot_confusion_matrix(cm, out_png, dpi=150)
        assert saved.exists()
        assert saved.stat().st_size > 1000


# ---------------------------------------------------------------------------
# 3. Streamlit App Helper Tests (No browser runtime required)
# ---------------------------------------------------------------------------
class TestStreamlitAppHelpers:
    def test_bgr_to_rgb_and_decode_image(self):
        bgr = np.zeros((32, 48, 3), dtype=np.uint8)
        bgr[:, :, 2] = 200  # red channel in BGR
        rgb = demo_app.bgr_to_rgb(bgr)
        assert rgb.shape == (32, 48, 3)
        assert int(rgb[0, 0, 0]) == 200

        gray = np.full((16, 16), 128, dtype=np.uint8)
        rgb_from_gray = demo_app.bgr_to_rgb(gray)
        assert rgb_from_gray.shape == (16, 16, 3)

        ok, encoded = cv2.imencode(".png", bgr)
        assert ok
        decoded = demo_app.decode_uploaded_image(encoded.tobytes())
        assert decoded is not None and decoded.shape == (32, 48, 3)
        assert demo_app.decode_uploaded_image(b"") is None

    def test_generate_demo_sample_images(self):
        sign = demo_app.generate_demo_sample_image("signboard")
        receipt = demo_app.generate_demo_sample_image("receipt")
        assert sign.ndim == 3 and sign.shape[2] == 3
        assert receipt.ndim == 3 and receipt.shape[2] == 3
        assert sign.shape != receipt.shape

    def test_build_preset_dip_all_domains(self):
        for preset in [
            "Biển hiệu / Cảnh tự nhiên (ICDAR 2015)",
            "Giấy tờ / Biểu mẫu (FUNSD)",
            "Hóa đơn bán lẻ (SROIE)",
            "Tắt DIP (Baseline gốc)",
        ]:
            cfg = demo_app.build_preset_dip(preset)
            assert "denoise_method" in cfg
            assert "enable_clahe" in cfg
            assert "use_perspective_roi" in cfg

        off = demo_app.build_preset_dip("Tắt DIP (Baseline gốc)")
        assert off["enable_clahe"] is False
        assert off["denoise_method"] == "none"

    def test_serialize_pipeline_result(self):
        dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)
        res = PipelineResult(
            boxes=[_make_box(5, 5, 40, 20, text="HELLO", det_score=0.91, rec_score=0.88)],
            lines=["HELLO"],
            full_text="HELLO",
            annotated_image=dummy_img,
            preprocessed_image=dummy_img,
            timings_ms={"dip": 5.2, "detect": 12.1, "recognize": 8.3, "total": 25.6},
            fps=39.06,
        )
        raw_json = demo_app.serialize_pipeline_result(res)
        parsed = json.loads(raw_json)
        assert parsed["full_text"] == "HELLO"
        assert len(parsed["boxes"]) == 1
        assert parsed["boxes"][0]["text"] == "HELLO"
