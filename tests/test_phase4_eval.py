from __future__ import annotations

import numpy as np
import pytest

from src.detectors.base import TextBox
from src.evaluation.perturbations import (
    perturb_brightness_gamma,
    perturb_downscale,
    perturb_gaussian_noise,
    perturb_motion_blur,
    perturb_rotation,
)


def test_all_perturbations() -> None:
    img = np.full((240, 320, 3), 180, dtype=np.uint8)
    quad = np.array([[60, 80], [200, 80], [200, 120], [60, 120]], dtype=np.float32)
    gt = [TextBox(quad=quad, text="INVOICE")]

    assert perturb_brightness_gamma(img, 1.8).shape == img.shape
    assert perturb_gaussian_noise(img, 20.0).shape == img.shape
    assert perturb_motion_blur(img, 7).shape == img.shape
    assert perturb_downscale(img, 0.5).shape == img.shape

    rot_img, rot_boxes = perturb_rotation(img, 15.0, gt)
    assert rot_img.shape == img.shape
    assert rot_boxes is not None and len(rot_boxes) == 1
    assert rot_boxes[0].text == "INVOICE"
    assert not np.allclose(rot_boxes[0].quad, quad)


def test_detection_and_word_metrics() -> None:
    try:
        from src.evaluation.run_ablation import eval_detection_f1, eval_word_metrics, polygon_iou
    except ImportError:
        pytest.skip("Merge feat/roi-rectify into develop first")

    q1 = np.array([[0, 0], [100, 0], [100, 40], [0, 40]], dtype=np.float32)
    q2 = np.array([[10, 0], [100, 0], [100, 40], [10, 40]], dtype=np.float32)
    assert abs(polygon_iou(q1, q2) - 0.9) < 1e-5

    gt = {"img_1": [TextBox(quad=q1, text="COFFEE"), TextBox(quad=q1 + 200, text="", dont_care=True)]}
    pred = {
        "img_1": [
            TextBox(quad=q2, text="coffee", det_score=0.9),
            TextBox(quad=q1 + 200, text="x", det_score=0.5),
        ]
    }
    det = eval_detection_f1(gt, pred, iou_thresh=0.5)
    assert det["f1"] == pytest.approx(1.0)

    rec = eval_word_metrics([("COFFEE", "coffee"), ("OPEN", "0PEN")])
    assert rec["word_acc"] == pytest.approx(0.5)
    assert rec["cer"] == pytest.approx(1.0 / 10.0)
