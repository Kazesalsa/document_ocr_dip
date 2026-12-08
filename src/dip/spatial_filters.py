from __future__ import annotations

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def image_negative(image: np.ndarray) -> np.ndarray:
    return cv2.subtract(255, image)


def gamma_correction(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    if abs(gamma - 1.0) < 1e-4 or gamma <= 0:
        return image.copy()
    lut = np.array(
        [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(image, lut)


def contrast_stretching(image: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    if image.ndim == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = contrast_stretching(l_ch, low_pct=low_pct, high_pct=high_pct)
        return cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    r_min, r_max = np.percentile(image, (low_pct, high_pct))
    if r_max - r_min < 1e-5:
        return image.copy()
    stretched = (image.astype(np.float32) - r_min) * (255.0 / (r_max - r_min))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.equalizeHist(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.equalizeHist(l_ch)
    return cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def apply_clahe_gray(image: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    gray = to_grayscale(image)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_size), int(tile_size)))
    return clahe.apply(gray)


def apply_clahe_lab(image: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    if image.ndim == 2:
        return apply_clahe_gray(image, clip_limit=clip_limit, tile_size=tile_size)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_size), int(tile_size)))
    l_enh = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def denoise_image(image: np.ndarray, method: str = "bilateral", strength: int = 5) -> np.ndarray:
    method = method.lower()
    if method == "none":
        return image.copy()
    k = max(3, int(strength) | 1)
    if method == "gaussian":
        return cv2.GaussianBlur(image, (k, k), 0)
    if method == "median":
        return cv2.medianBlur(image, k)
    if method == "bilateral":
        sigma = float(strength) * 10.0
        return cv2.bilateralFilter(image, d=min(9, k + 2), sigmaColor=sigma, sigmaSpace=sigma)
    if method == "nlmeans":
        h_val = float(max(3, strength * 2))
        if image.ndim == 2:
            return cv2.fastNlMeansDenoising(image, None, h=h_val, templateWindowSize=7, searchWindowSize=21)
        return cv2.fastNlMeansDenoisingColored(
            image, None, h=h_val, hColor=h_val, templateWindowSize=7, searchWindowSize=21
        )
    raise ValueError(f"Unsupported denoise method: {method}")


def unsharp_mask_spatial(image: np.ndarray, amount: float = 0.8, sigma: float = 1.2) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
    sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def sauvola_threshold(
    gray: np.ndarray,
    window_size: int = 25,
    k: float = 0.2,
    r_dynamic: float = 128.0,
) -> np.ndarray:
    gray_u8 = to_grayscale(gray)
    win = max(3, int(window_size) | 1)
    gray_f = gray_u8.astype(np.float64)
    mean = cv2.boxFilter(gray_f, ddepth=-1, ksize=(win, win), borderType=cv2.BORDER_REFLECT)
    sq_mean = cv2.boxFilter(gray_f * gray_f, ddepth=-1, ksize=(win, win), borderType=cv2.BORDER_REFLECT)
    variance = np.maximum(sq_mean - mean * mean, 0.0)
    std = np.sqrt(variance)
    thresh = mean * (1.0 + k * ((std / r_dynamic) - 1.0))
    return np.where(gray_f > thresh, 255, 0).astype(np.uint8)


def threshold_image(image: np.ndarray, method: str = "sauvola", block_size: int = 15, c_val: int = 4) -> np.ndarray:
    gray = to_grayscale(image)
    method = method.lower()
    if method == "none":
        return gray
    if method == "global":
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        return binary
    if method == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    if method == "adaptive_gaussian":
        blk = max(3, int(block_size) | 1)
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blk, c_val)
    if method == "adaptive_mean":
        blk = max(3, int(block_size) | 1)
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, blk, c_val)
    if method == "sauvola":
        return sauvola_threshold(gray, window_size=max(11, block_size | 1))
    raise ValueError(f"Unsupported threshold method: {method}")


def morphological_op(
    image: np.ndarray,
    op: str = "open",
    kernel_size: tuple[int, int] = (3, 3),
    iterations: int = 1,
) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    op = op.lower()
    if op == "erode":
        return cv2.erode(image, kernel, iterations=iterations)
    if op == "dilate":
        return cv2.dilate(image, kernel, iterations=iterations)
    mapping = {
        "open": cv2.MORPH_OPEN,
        "close": cv2.MORPH_CLOSE,
        "tophat": cv2.MORPH_TOPHAT,
        "blackhat": cv2.MORPH_BLACKHAT,
    }
    if op not in mapping:
        raise ValueError(f"Unsupported morphological op: {op}")
    return cv2.morphologyEx(image, mapping[op], kernel, iterations=iterations)
