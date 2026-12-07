"""Shared configuration package."""

from configs.default_config import (
    CRNN_CROPS_DIR,
    DATA_DIR,
    FUNSD_DIR,
    ICDAR15_DIR,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    SROIE_DIR,
    TESSDATA_DIR,
    WEIGHTS_DIR,
    DetectorConfig,
    DIPConfig,
    PipelineConfig,
    RecognizerConfig,
)

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "ICDAR15_DIR",
    "FUNSD_DIR",
    "SROIE_DIR",
    "CRNN_CROPS_DIR",
    "WEIGHTS_DIR",
    "TESSDATA_DIR",
    "OUTPUTS_DIR",
    "DIPConfig",
    "DetectorConfig",
    "RecognizerConfig",
    "PipelineConfig",
]
