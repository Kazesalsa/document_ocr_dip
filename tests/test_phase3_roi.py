from __future__ import annotations

import cv2
import numpy as np

from src.dip import (
    crop_axis_aligned_roi,
    is_blurry_roi,
    prepare_roi_for_ocr,
    rectify_text_roi,
)


def test_axis_aligned_vs_perspective_rectify() -> None:
    img = np.full((300, 400, 3), 240, dtype=np.uint8)
    quad = np.array([[60, 120], [220, 80], [232, 125], [72, 165]], dtype=np.float32)
    base_crop = crop_axis_aligned_roi(img, quad)
    rect_crop = rectify_text_roi(img, quad, padding_ratio=0.08, min_height=32)

    assert base_crop.shape[0] > 40 and base_crop.shape[1] > 100
    assert rect_crop.shape[0] >= 32
    assert rect_crop.shape[1] > rect_crop.shape[0]


def test_vertical_auto_rotate_and_upscale() -> None:
    img = np.full((300, 200, 3), 255, dtype=np.uint8)
    vertical_quad = np.array([[80, 40], [100, 40], [100, 160], [80, 160]], dtype=np.float32)
    rect = rectify_text_roi(img, vertical_quad, padding_ratio=0.0, min_height=32, auto_rotate_vertical=True)
    assert rect.shape[0] >= 32
    assert rect.shape[1] > rect.shape[0]


def test_prepare_roi_dark_background_auto_invert() -> None:
    dark_sign = np.full((50, 160, 3), 20, dtype=np.uint8)
    cv2.putText(dark_sign, "EXIT", (25, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (240, 240, 240), 3)

    tess_roi = prepare_roi_for_ocr(dark_sign, mode="tesseract", binarize="otsu", auto_invert=True, border_px=8)
    crnn_roi = prepare_roi_for_ocr(dark_sign, mode="crnn", adaptive_sharpen=True)

    assert tess_roi.ndim == 2
    assert float(np.mean(tess_roi[:6, :])) > 200.0
    assert crnn_roi.ndim == 2 and crnn_roi.shape == (50, 160)


def test_blur_detection_flag() -> None:
    sharp = np.full((60, 140), 255, dtype=np.uint8)
    cv2.putText(sharp, "TEST", (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3)
    blurry = cv2.GaussianBlur(sharp, (15, 15), 5.0)
    assert not is_blurry_roi(sharp, threshold=80.0)
    assert is_blurry_roi(blurry, threshold=80.0)
