from __future__ import annotations

import cv2
import numpy as np


def _to_gray_float(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return gray.astype(np.float32)


def compute_fft_spectrum(image: np.ndarray) -> np.ndarray:
    gray = _to_gray_float(image)
    f = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(f_shift))
    spec = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    return spec.astype(np.uint8)


def build_frequency_filter(
    shape: tuple[int, int],
    filter_type: str = "gaussian_lp",
    d0: float = 40.0,
    order: int = 2,
) -> np.ndarray:
    rows, cols = shape
    u = np.arange(rows) - rows / 2.0
    v = np.arange(cols) - cols / 2.0
    vv, uu = np.meshgrid(v, u)
    dist = np.sqrt(uu * uu + vv * vv)
    d0 = max(float(d0), 1e-5)

    ftype = filter_type.lower()
    if ftype == "ideal_lp":
        return (dist <= d0).astype(np.float32)
    if ftype == "butterworth_lp":
        return (1.0 / (1.0 + (dist / d0) ** (2 * order))).astype(np.float32)
    if ftype == "gaussian_lp":
        return np.exp(-(dist * dist) / (2.0 * d0 * d0)).astype(np.float32)
    if ftype == "ideal_hp":
        return (dist > d0).astype(np.float32)
    if ftype == "butterworth_hp":
        safe_dist = np.maximum(dist, 1e-5)
        h = 1.0 / (1.0 + (d0 / safe_dist) ** (2 * order))
        h[rows // 2, cols // 2] = 0.0
        return h.astype(np.float32)
    if ftype == "gaussian_hp":
        return (1.0 - np.exp(-(dist * dist) / (2.0 * d0 * d0))).astype(np.float32)

    raise ValueError(f"Unsupported frequency filter type: {filter_type}")


def apply_frequency_filter(
    image: np.ndarray,
    filter_type: str = "gaussian_lp",
    d0: float = 40.0,
    order: int = 2,
    zero_pad: bool = True,
) -> np.ndarray:
    if image.ndim == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_filt = apply_frequency_filter(l_ch, filter_type=filter_type, d0=d0, order=order, zero_pad=zero_pad)
        return cv2.cvtColor(cv2.merge([l_filt, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    m, n = image.shape
    f_in = image.astype(np.float32)
    p, q = (2 * m, 2 * n) if zero_pad else (m, n)
    padded = np.zeros((p, q), dtype=np.float32)
    padded[:m, :n] = f_in

    f_shift = np.fft.fftshift(np.fft.fft2(padded))
    effective_d0 = d0 * 2.0 if zero_pad else d0
    h_uv = build_frequency_filter((p, q), filter_type=filter_type, d0=effective_d0, order=order)
    g_spatial = np.real(np.fft.ifft2(np.fft.ifftshift(f_shift * h_uv)))[:m, :n]
    return np.clip(g_spatial, 0, 255).astype(np.uint8)


def gaussian_lowpass_join_strokes(image: np.ndarray, d0: float = 80.0) -> np.ndarray:
    return apply_frequency_filter(image, filter_type="gaussian_lp", d0=d0, zero_pad=True)


def unsharp_highboost_frequency(
    image: np.ndarray,
    d0: float = 35.0,
    k1: float = 1.0,
    k2: float = 0.8,
) -> np.ndarray:
    if image.ndim == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_enh = unsharp_highboost_frequency(l_ch, d0=d0, k1=k1, k2=k2)
        return cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    m, n = image.shape
    p, q = 2 * m, 2 * n
    padded = np.zeros((p, q), dtype=np.float32)
    padded[:m, :n] = image.astype(np.float32)

    f_shift = np.fft.fftshift(np.fft.fft2(padded))
    h_hp = build_frequency_filter((p, q), filter_type="gaussian_hp", d0=d0 * 2.0)
    h_hfe = k1 + k2 * h_hp
    g_spatial = np.real(np.fft.ifft2(np.fft.ifftshift(f_shift * h_hfe)))[:m, :n]
    return np.clip(g_spatial, 0, 255).astype(np.uint8)


def homomorphic_filter(
    image: np.ndarray,
    gamma_l: float = 0.5,
    gamma_h: float = 1.6,
    c: float = 1.0,
    d0: float = 30.0,
) -> np.ndarray:
    if image.ndim == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_filtered = homomorphic_filter(l_ch, gamma_l=gamma_l, gamma_h=gamma_h, c=c, d0=d0)
        return cv2.cvtColor(cv2.merge([l_filtered, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    m, n = image.shape
    p, q = 2 * m, 2 * n
    img_f = image.astype(np.float32) / 255.0
    log_img = np.log1p(img_f)

    padded = np.zeros((p, q), dtype=np.float32)
    padded[:m, :n] = log_img

    f_shift = np.fft.fftshift(np.fft.fft2(padded))
    u = np.arange(p) - p / 2.0
    v = np.arange(q) - q / 2.0
    vv, uu = np.meshgrid(v, u)
    d_sq = uu * uu + vv * vv
    d0_eff = max(float(d0) * 2.0, 1e-5)

    h_uv = (gamma_h - gamma_l) * (1.0 - np.exp(-c * (d_sq / (d0_eff * d0_eff)))) + gamma_l
    g_log = np.real(np.fft.ifft2(np.fft.ifftshift(f_shift * h_uv)))[:m, :n]
    g_exp = np.expm1(np.clip(g_log, -5.0, 5.0))

    lo, hi = np.percentile(g_exp, (1.0, 99.0))
    if hi - lo < 1e-5:
        return image.copy()
    out = (g_exp - lo) * (255.0 / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)
