from __future__ import annotations

import cv2
import numpy as np

from src.data_utils import order_quad_points


def detect_and_warp_document(
    image: np.ndarray,
    min_area_ratio: float = 0.2,
) -> tuple[np.ndarray, np.ndarray | None]:
    h, w = image.shape[:2]
    scale = 1.0
    if max(h, w) > 1000:
        scale = 1000.0 / max(h, w)
        small = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = image.copy()

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    img_area = small.shape[0] * small.shape[1]
    doc_quad = None
    for cnt in contours[:5]:
        area = cv2.contourArea(cnt)
        if area < img_area * min_area_ratio:
            break
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            doc_quad = approx.reshape(4, 2).astype(np.float32) / scale
            break

    if doc_quad is None:
        return image.copy(), None

    ordered = order_quad_points(doc_quad)
    tl, tr, br, bl = ordered
    max_w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    max_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))

    if max_w < 50 or max_h < 50:
        return image.copy(), None

    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(image, matrix, (max_w, max_h), flags=cv2.INTER_CUBIC)
    return warped, ordered


def estimate_skew_angle(image: np.ndarray, max_skew: float = 20.0) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=80,
        minLineLength=max(30, image.shape[1] // 10),
        maxLineGap=15,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if x2 == x1:
            continue
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) <= max_skew:
            angles.append(angle)

    if not angles:
        return 0.0
    return float(np.median(angles))


def deskew_image(image: np.ndarray, max_skew: float = 20.0) -> tuple[np.ndarray, float]:
    angle = estimate_skew_angle(image, max_skew=max_skew)
    if abs(angle) < 0.5:
        return image.copy(), 0.0

    h, w = image.shape[:2]
    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, angle
