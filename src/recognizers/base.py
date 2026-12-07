"""Base interfaces for OCR recognizers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class RecognitionResult:
    """Output of recognizing a single cropped text region."""

    text: str
    confidence: float
    processed_roi: np.ndarray | None = None


class BaseRecognizer(ABC):
    """Abstract base class for text recognizers."""

    name: str = "base"

    @abstractmethod
    def recognize(self, roi: np.ndarray) -> RecognitionResult:
        """Recognize text from a single cropped/rectified ROI image."""
