"""Smoke & unit tests for SV2 pretrained models (EAST, CRAFT, Tesseract 5, CRNN ONNX)."""

from __future__ import annotations

import cv2
import numpy as np

from configs.default_config import DetectorConfig, RecognizerConfig
from src.detectors.craft_detector import CRAFTDetector
from src.detectors.east_detector import EASTDetector
from src.recognizers.crnn_onnx_recognizer import CRNNOnnxRecognizer
from src.recognizers.tesseract_recognizer import TesseractRecognizer


def _make_scene_image() -> np.ndarray:
    """Create a synthetic high-contrast scene image with two clear words."""
    img = np.full((320, 640, 3), 245, dtype=np.uint8)
    cv2.putText(img, "OPEN", (80, 140), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (20, 20, 20), 6, cv2.LINE_AA)
    cv2.putText(img, "HOTEL", (330, 230), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (20, 20, 20), 6, cv2.LINE_AA)
    return img


def _make_word_crop(word: str = "HELLO") -> np.ndarray:
    """Create a tight single-word crop suitable for Tesseract / CRNN."""
    img = np.full((64, 220, 3), 255, dtype=np.uint8)
    cv2.putText(img, word, (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3, cv2.LINE_AA)
    return img


def test_east_detector_detects_text() -> None:
    detector = EASTDetector(DetectorConfig(name="east", east_conf_threshold=0.3))
    result = detector.detect(_make_scene_image())

    assert len(result.boxes) >= 1
    assert result.heatmap is not None and result.heatmap.shape == (320, 640, 3)
    assert result.inference_ms >= 0.0
    for box in result.boxes:
        assert box.quad.shape == (4, 2)
        assert box.det_score >= 0.3


def test_craft_detector_detects_text() -> None:
    detector = CRAFTDetector(DetectorConfig(name="craft"), device="cpu")
    result = detector.detect(_make_scene_image())

    assert len(result.boxes) >= 1
    assert result.heatmap is not None and result.heatmap.shape == (320, 640, 3)
    assert result.inference_ms >= 0.0
    for box in result.boxes:
        assert box.quad.shape == (4, 2)
        assert box.det_score > 0.0


def test_tesseract_recognizer_reads_word() -> None:
    recognizer = TesseractRecognizer(RecognizerConfig(name="tesseract", tesseract_lang="eng", tesseract_psm=7))
    res = recognizer.recognize(_make_word_crop("HELLO"))

    assert "HELLO" in res.text.upper()
    assert res.confidence > 0.0


def test_crnn_onnx_recognizer_reads_word() -> None:
    recognizer = CRNNOnnxRecognizer(RecognizerConfig(name="crnn_onnx"))
    res = recognizer.recognize(_make_word_crop("hello"))

    assert "hello" in res.text.lower()
    assert res.confidence > 0.0
