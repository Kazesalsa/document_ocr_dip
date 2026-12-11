from __future__ import annotations

import cv2
import numpy as np

from src.data_utils import order_quad_points
from src.dip.spatial_filters import (
    image_negative,
    morphological_op,
    threshold_image,
    to_grayscale,
    unsharp_mask_spatial,
)


def crop_axis_aligned_roi(image: np.ndarray, quad: np.ndarray, padding_ratio: float = 0.0) -> np.ndarray:
    h, w = image.shape[:2]
    pts = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)

    pad_x = (x_max - x_min) * padding_ratio
    pad_y = (y_max - y_min) * padding_ratio

    x1 = max(0, int(np.floor(x_min - pad_x)))
    y1 = max(0, int(np.floor(y_min - pad_y)))
    x2 = min(w, int(np.ceil(x_max + pad_x)))
    y2 = min(h, int(np.ceil(y_max + pad_y)))

    if x2 <= x1 or y2 <= y1:
        return np.zeros((32, 32, 3), dtype=np.uint8) if image.ndim == 3 else np.zeros((32, 32), dtype=np.uint8)
    return image[y1:y2, x1:x2].copy()


def rectify_text_roi(
    image: np.ndarray,
    quad: np.ndarray,
    padding_ratio: float = 0.08,
    min_height: int = 32,
    auto_rotate_vertical: bool = True,
) -> np.ndarray:
    pts = order_quad_points(quad)
    tl, tr, br, bl = pts

    if padding_ratio > 0:
        top_vec = tr - tl
        left_vec = bl - tl
        w_len = max(float(np.linalg.norm(top_vec)), 1.0)
        h_len = max(float(np.linalg.norm(left_vec)), 1.0)
        unit_w = top_vec / w_len
        unit_h = left_vec / h_len
        pad_x = padding_ratio * min(h_len * 0.8, w_len * 0.25)
        pad_y = padding_ratio * h_len

        tl = tl - unit_w * pad_x - unit_h * pad_y
        tr = tr + unit_w * pad_x - unit_h * pad_y
        br = br + unit_w * pad_x + unit_h * pad_y
        bl = bl - unit_w * pad_x + unit_h * pad_y
        pts = np.array([tl, tr, br, bl], dtype=np.float32)

    width_top = np.linalg.norm(pts[1] - pts[0])
    width_bottom = np.linalg.norm(pts[2] - pts[3])
    target_w = max(int(round(max(width_top, width_bottom))), 4)

    height_right = np.linalg.norm(pts[1] - pts[2])
    height_left = np.linalg.norm(pts[0] - pts[3])
    target_h = max(int(round(max(height_right, height_left))), 4)

    dst = np.array(
        [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(
        image,
        homography,
        (target_w, target_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if auto_rotate_vertical and warped.shape[0] > warped.shape[1] * 1.5:
        warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if min_height > 0 and warped.shape[0] < min_height:
        scale = float(min_height) / float(warped.shape[0])
        new_w = max(int(round(warped.shape[1] * scale)), 4)
        warped = cv2.resize(warped, (new_w, min_height), interpolation=cv2.INTER_CUBIC)

    return warped


def is_blurry_roi(roi: np.ndarray, threshold: float = 80.0) -> bool:
    gray = to_grayscale(roi)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return lap_var < threshold


def prepare_roi_for_ocr(
    roi: np.ndarray,
    mode: str = "tesseract",
    binarize: str = "sauvola",
    auto_invert: bool = True,
    adaptive_sharpen: bool = True,
    border_px: int = 8,
) -> np.ndarray:
    gray = to_grayscale(roi)

    if adaptive_sharpen and is_blurry_roi(gray):
        gray = unsharp_mask_spatial(gray, amount=0.7, sigma=1.0)

    mode = mode.lower()
    if mode == "crnn":
        return gray

    if binarize != "none":
        block_size = max(11, min(31, (min(gray.shape[:2]) // 2) | 1))
        proc = threshold_image(gray, method=binarize, block_size=block_size)
    else:
        proc = gray

    if auto_invert:
        border = np.concatenate([proc[0, :], proc[-1, :], proc[:, 0], proc[:, -1]])
        if float(np.mean(border)) < 127.0:
            proc = image_negative(proc)

    if binarize != "none" and min(proc.shape[:2]) >= 28:
        proc = morphological_op(proc, op="close", kernel_size=(2, 2), iterations=1)

    if border_px > 0:
        proc = cv2.copyMakeBorder(
            proc,
            border_px,
            border_px,
            border_px,
            border_px,
            cv2.BORDER_CONSTANT,
            value=255,
        )
    return proc
