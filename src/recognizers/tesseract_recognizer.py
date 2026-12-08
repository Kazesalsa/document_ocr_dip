"""Tesseract 5 OCR recognizer wrapper using pytesseract."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from configs.default_config import RecognizerConfig
from src.recognizers.base import BaseRecognizer, RecognitionResult


def _resolve_tesseract_cmd() -> str | None:
    cmd = shutil.which("tesseract")
    if cmd:
        return cmd
    candidates = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return None


class TesseractRecognizer(BaseRecognizer):
    """OCR recognizer backed by Tesseract 5 LSTM engine."""

    name = "tesseract"

    def __init__(self, config: RecognizerConfig | None = None) -> None:
        self.cfg = config or RecognizerConfig(name="tesseract")
        tesseract_cmd = _resolve_tesseract_cmd()
        if not tesseract_cmd:
            raise EnvironmentError(
                "Khong tim thay file thuc thi 'tesseract'. "
                "Hay cai dat Tesseract-OCR hoac them vao PATH."
            )
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def _build_tess_config(self) -> str:
        parts = [f"--oem {int(self.cfg.tesseract_oem)}", f"--psm {int(self.cfg.tesseract_psm)}"]
        tessdata_dir = Path(self.cfg.tessdata_dir)
        if tessdata_dir.exists() and any(tessdata_dir.glob("*.traineddata")):
            # Use TESSDATA_PREFIX env var so Windows shlex(posix=False) doesn't keep literal quotes
            os.environ["TESSDATA_PREFIX"] = str(tessdata_dir.resolve())
        return " ".join(parts)

    def recognize(self, roi: np.ndarray) -> RecognitionResult:
        if roi is None or roi.size == 0 or roi.shape[0] < 4 or roi.shape[1] < 4:
            return RecognitionResult(text="", confidence=0.0, processed_roi=roi)

        rgb = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB) if roi.ndim == 2 else cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        tess_cfg = self._build_tess_config()

        data = pytesseract.image_to_data(
            rgb,
            lang=self.cfg.tesseract_lang,
            config=tess_cfg,
            output_type=Output.DICT,
        )

        words: list[str] = []
        confs: list[float] = []
        for txt, conf in zip(data.get("text", []), data.get("conf", [])):
            cleaned = str(txt).strip()
            if not cleaned:
                continue
            words.append(cleaned)
            try:
                c = float(conf)
                if c >= 0.0:
                    confs.append(c / 100.0)
            except (TypeError, ValueError):
                pass

        text = " ".join(words)
        confidence = float(sum(confs) / len(confs)) if confs else 0.0
        return RecognitionResult(text=text, confidence=confidence, processed_roi=roi)
