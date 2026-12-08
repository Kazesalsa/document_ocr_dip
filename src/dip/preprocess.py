from __future__ import annotations

import numpy as np

from configs.default_config import DIPConfig
from src.dip.frequency_filters import homomorphic_filter
from src.dip.geometry import deskew_image, detect_and_warp_document
from src.dip.spatial_filters import (
    apply_clahe_lab,
    denoise_image,
    gamma_correction,
    unsharp_mask_spatial,
)


def preprocess_document_image(
    image: np.ndarray,
    config: DIPConfig,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    intermediates: dict[str, np.ndarray] = {"original": image.copy()}
    current = image.copy()

    if config.enable_doc_warp:
        warped, found_quad = detect_and_warp_document(current)
        if found_quad is not None:
            current = warped
            intermediates["doc_warped"] = current.copy()

    if config.enable_deskew:
        deskewed, angle = deskew_image(current)
        if abs(angle) > 0.5:
            current = deskewed
            intermediates["deskewed"] = current.copy()

    if config.denoise_method != "none":
        current = denoise_image(current, method=config.denoise_method, strength=config.denoise_strength)
        intermediates[f"denoised_{config.denoise_method}"] = current.copy()

    if abs(config.gamma - 1.0) >= 0.05:
        current = gamma_correction(current, gamma=config.gamma)
        intermediates["gamma_corrected"] = current.copy()

    if config.enable_homomorphic:
        current = homomorphic_filter(
            current,
            gamma_l=config.homomorphic_gamma_l,
            gamma_h=config.homomorphic_gamma_h,
            d0=config.homomorphic_d0,
        )
        intermediates["homomorphic"] = current.copy()

    if config.enable_clahe:
        current = apply_clahe_lab(current, clip_limit=config.clahe_clip_limit, tile_size=config.clahe_tile_size)
        intermediates["clahe_lab"] = current.copy()

    if config.enable_sharpen:
        current = unsharp_mask_spatial(current, amount=config.sharpen_amount)
        intermediates["sharpened"] = current.copy()

    intermediates["preprocessed_final"] = current.copy()
    return current, intermediates
