from __future__ import annotations

import cv2
import numpy as np

from configs.default_config import DIPConfig
from src.detectors.mser_baseline import MSERDetector
from src.dip.frequency_filters import (
    apply_frequency_filter,
    compute_fft_spectrum,
    gaussian_lowpass_join_strokes,
    homomorphic_filter,
    unsharp_highboost_frequency,
)
from src.dip.geometry import deskew_image, detect_and_warp_document
from src.dip.preprocess import preprocess_document_image
from src.dip.spatial_filters import (
    apply_clahe_lab,
    contrast_stretching,
    denoise_image,
    gamma_correction,
    histogram_equalization,
    image_negative,
    morphological_op,
    sauvola_threshold,
    threshold_image,
    unsharp_mask_spatial,
)


def _sample_text_image() -> np.ndarray:
    img = np.full((320, 640, 3), 240, dtype=np.uint8)
    cv2.putText(img, "OPEN 24H", (70, 130), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (25, 25, 25), 5, cv2.LINE_AA)
    cv2.putText(img, "HCMUTE 2026", (70, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (25, 25, 25), 4, cv2.LINE_AA)
    return img


def test_spatial_filters() -> None:
    img = _sample_text_image()
    assert image_negative(img).shape == img.shape
    assert gamma_correction(img, 0.6).shape == img.shape
    assert contrast_stretching(img).shape == img.shape
    assert histogram_equalization(img).shape == img.shape
    assert apply_clahe_lab(img, 2.0, 8).shape == img.shape
    assert denoise_image(img, "bilateral", 5).shape == img.shape
    assert denoise_image(img, "median", 3).shape == img.shape
    assert denoise_image(img, "gaussian", 3).shape == img.shape
    assert unsharp_mask_spatial(img, 0.8).shape == img.shape
    binary = sauvola_threshold(img, 21)
    assert binary.ndim == 2 and set(np.unique(binary)).issubset({0, 255})
    assert threshold_image(img, "otsu").ndim == 2
    assert morphological_op(binary, "open").shape == binary.shape


def test_frequency_filters() -> None:
    img = _sample_text_image()
    spec = compute_fft_spectrum(img)
    assert spec.shape == img.shape[:2] and spec.dtype == np.uint8
    assert apply_frequency_filter(img, "butterworth_lp", d0=40.0).shape == img.shape
    assert apply_frequency_filter(img, "gaussian_hp", d0=30.0).shape == img.shape
    assert gaussian_lowpass_join_strokes(img, d0=80.0).shape == img.shape
    assert unsharp_highboost_frequency(img, d0=35.0).shape == img.shape
    assert homomorphic_filter(img, 0.5, 1.6, 1.0, 30.0).shape == img.shape


def test_geometry_and_preprocess() -> None:
    img = _sample_text_image()
    warped, _ = detect_and_warp_document(img)
    assert warped.ndim == 3
    deskewed, angle = deskew_image(img)
    assert deskewed.shape == img.shape and abs(angle) <= 20.0

    cfg = DIPConfig(
        denoise_method="bilateral",
        gamma=0.9,
        enable_homomorphic=True,
        enable_clahe=True,
        enable_sharpen=True,
    )
    proc, steps = preprocess_document_image(img, cfg)
    assert proc.shape == img.shape
    assert "clahe_lab" in steps and "homomorphic" in steps and "preprocessed_final" in steps


def test_mser_baseline_detector() -> None:
    img = _sample_text_image()
    detector = MSERDetector()
    res = detector.detect(img)
    assert len(res.boxes) >= 2
    assert res.heatmap is not None and res.heatmap.shape == img.shape
    assert res.inference_ms > 0
