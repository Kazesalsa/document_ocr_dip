"""Text recognizers package (shared interfaces for Tesseract & CRNN)."""

from src.recognizers.base import BaseRecognizer, RecognitionResult

__all__ = ["BaseRecognizer", "RecognitionResult"]
