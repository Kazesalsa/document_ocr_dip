from __future__ import annotations

import cv2
import numpy as np

from src.data_utils import order_quad_points
from src.detectors.base import TextBox
from src.dip.spatial_filters import gamma_correction


def perturb_brightness_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    return gamma_correction(image, gamma=gamma)


def perturb_gaussian_noise(image: np.ndarray, sigma: float, seed: int = 42) -> np.ndarray:
    if sigma <= 0:
        return image.copy()
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def perturb_motion_blur(image: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size <= 1:
        return image.copy()
    k = int(kernel_size) | 1
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(image, -1, kernel)


def perturb_downscale(image: np.ndarray, scale_factor: float) -> np.ndarray:
    if scale_factor >= 0.99:
        return image.copy()
    h, w = image.shape[:2]
    low_w = max(16, int(round(w * scale_factor)))
    low_h = max(16, int(round(h * scale_factor)))
    small = cv2.resize(image, (low_w, low_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def perturb_rotation(
    image: np.ndarray,
    angle_deg: float,
    gt_boxes: list[TextBox] | None = None,
) -> tuple[np.ndarray, list[TextBox] | None]:
    if abs(angle_deg) < 1e-3:
        return image.copy(), gt_boxes

    h, w = image.shape[:2]
    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rotated = cv2.warpAffine(image, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    if gt_boxes is None:
        return rotated, None

    rot_boxes: list[TextBox] = []
    for box in gt_boxes:
        ones = np.ones((4, 1), dtype=np.float32)
        pts_h = np.hstack([box.quad, ones])
        new_pts = (rot_mat @ pts_h.T).T.astype(np.float32)
        if (
            np.max(new_pts[:, 0]) < 0
            or np.min(new_pts[:, 0]) >= w
            or np.max(new_pts[:, 1]) < 0
            or np.min(new_pts[:, 1]) >= h
        ):
            continue
        new_pts[:, 0] = np.clip(new_pts[:, 0], 0, w - 1)
        new_pts[:, 1] = np.clip(new_pts[:, 1], 0, h - 1)
        rot_boxes.append(
            TextBox(
                quad=order_quad_points(new_pts),
                det_score=box.det_score,
                text=box.text,
                dont_care=box.dont_care,
            )
        )
    return rotated, rot_boxes
