"""Text detectors package (shared interfaces for MSER, EAST, CRAFT)."""

from src.detectors.base import BaseDetector, DetectionResult, TextBox

__all__ = ["BaseDetector", "DetectionResult", "TextBox"]
