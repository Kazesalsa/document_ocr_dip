"""CRNN ONNX OCR recognizer wrapper using OpenCV DNN + greedy CTC decode."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from configs.default_config import RecognizerConfig
from src.recognizers.base import BaseRecognizer, RecognitionResult


class CRNNOnnxRecognizer(BaseRecognizer):
    """OCR recognizer backed by OpenCV CRNN ONNX model with CTC greedy decoding."""

    name = "crnn_onnx"

    def __init__(self, config: RecognizerConfig | None = None) -> None:
        self.cfg = config or RecognizerConfig(name="crnn_onnx")
        weights_path = Path(self.cfg.crnn_onnx_weights)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Khong tim thay weights CRNN ONNX tai '{weights_path}'. "
                "Hay chay: python scripts/download_assets.py --only crnn_onnx"
            )
        self.net = cv2.dnn.readNetFromONNX(str(weights_path))
        self.alphabet = self.cfg.crnn_alphabet

    def _ctc_greedy_decode(self, raw_logits: np.ndarray) -> tuple[str, float]:
        """Decode CTC logits of shape (T, 1, C) or (1, T, C) into (text, confidence)."""
        logits = np.squeeze(raw_logits)
        if logits.ndim != 2:
            raise ValueError(f"Unexpected CRNN output shape: {raw_logits.shape}")

        # Ensure shape is (T, C) where C == len(alphabet) + 1
        expected_classes = len(self.alphabet) + 1
        if logits.shape[1] != expected_classes and logits.shape[0] == expected_classes:
            logits = logits.T

        # Stable softmax along class axis
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

        pred_indices = np.argmax(probs, axis=1)
        max_probs = np.max(probs, axis=1)

        chars: list[str] = []
        char_confs: list[float] = []
        prev_idx = 0  # index 0 is CTC blank

        for step_idx, char_idx in enumerate(pred_indices):
            idx = int(char_idx)
            if idx != 0 and idx != prev_idx:
                alpha_pos = idx - 1
                if 0 <= alpha_pos < len(self.alphabet):
                    chars.append(self.alphabet[alpha_pos])
                    char_confs.append(float(max_probs[step_idx]))
            prev_idx = idx

        text = "".join(chars)
        confidence = float(sum(char_confs) / len(char_confs)) if char_confs else 0.0
        return text, confidence

    def recognize(self, roi: np.ndarray) -> RecognitionResult:
        if roi is None or roi.size == 0 or roi.shape[0] < 2 or roi.shape[1] < 2:
            return RecognitionResult(text="", confidence=0.0, processed_roi=roi)

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        target_w = int(self.cfg.crnn_img_width)
        target_h = int(self.cfg.crnn_img_height)

        resized = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        blob = cv2.dnn.blobFromImage(
            resized,
            scalefactor=1.0 / 127.5,
            size=(target_w, target_h),
            mean=127.5,
            swapRB=False,
            crop=False,
        )
        self.net.setInput(blob)
        output = self.net.forward()
        text, confidence = self._ctc_greedy_decode(output)
        return RecognitionResult(text=text, confidence=confidence, processed_roi=resized)
