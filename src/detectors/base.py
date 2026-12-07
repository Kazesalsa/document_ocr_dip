"""Base interfaces and data structures for text detection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TextBox:
    """A single detected (and optionally recognized) text region."""

    quad: np.ndarray  # shape (4, 2), float32 clockwise vertices [TL, TR, BR, BL]
    det_score: float = 1.0
    text: str = ""
    rec_score: float = 0.0
    dont_care: bool = False

    def __post_init__(self) -> None:
        self.quad = np.asarray(self.quad, dtype=np.float32).reshape(4, 2)

    @property
    def center(self) -> tuple[float, float]:
        c = self.quad.mean(axis=0)
        return float(c[0]), float(c[1])

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        x_min, y_min = self.quad.min(axis=0)
        x_max, y_max = self.quad.max(axis=0)
        return int(x_min), int(y_min), int(x_max), int(y_max)

    @property
    def area(self) -> float:
        x = self.quad[:, 0]
        y = self.quad[:, 1]
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


@dataclass
class DetectionResult:
    """Output of a text detector including optional score heatmap for visualization."""

    boxes: list[TextBox] = field(default_factory=list)
    heatmap: np.ndarray | None = None  # uint8 BGR heatmap overlay or score visualization
    inference_ms: float = 0.0


class BaseDetector(ABC):
    """Abstract base class for all text detectors."""

    name: str = "base"

    @abstractmethod
    def detect(self, image: np.ndarray) -> DetectionResult:
        """Detect quadrilateral text regions in a BGR image."""
