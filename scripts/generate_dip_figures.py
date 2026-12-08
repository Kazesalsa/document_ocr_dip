from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs import FUNSD_DIR, ICDAR15_DIR, OUTPUTS_DIR, SROIE_DIR
from src.detectors.mser_baseline import MSERDetector
from src.dip.frequency_filters import (
    compute_fft_spectrum,
    gaussian_lowpass_join_strokes,
    homomorphic_filter,
    unsharp_highboost_frequency,
)
from src.dip.geometry import deskew_image, detect_and_warp_document
from src.dip.spatial_filters import (
    apply_clahe_lab,
    denoise_image,
    gamma_correction,
    image_negative,
    sauvola_threshold,
    to_grayscale,
)


def _pick_first_image(folder: Path, ext: str) -> np.ndarray:
    files = sorted(folder.glob(f"*.{ext}"))
    if not files:
        raise FileNotFoundError(f"No .{ext} images found in {folder}")
    img = cv2.imread(str(files[0]))
    if img is None:
        raise RuntimeError(f"Failed to read {files[0]}")
    return img


def _make_tilted_receipt(receipt: np.ndarray) -> np.ndarray:
    h, w = receipt.shape[:2]
    scale = 520.0 / max(h, w)
    resized = cv2.resize(receipt, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    rh, rw = resized.shape[:2]
    src = np.array([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]], dtype=np.float32)
    dst = np.array([[95, 50], [505, 80], [545, 575], [65, 545]], dtype=np.float32)
    hom = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(resized, hom, (620, 620), borderValue=(45, 50, 55))
    yy, xx = np.mgrid[0:620, 0:620]
    shadow = 1.0 - 0.5 * np.clip(((xx + yy) - 500) / 500.0, 0.0, 1.0)
    return np.clip(warped.astype(np.float32) * shadow[:, :, None], 0, 255).astype(np.uint8)


def save_spatial_figure(scene_img: np.ndarray, receipt_img: np.ndarray, out_path: Path) -> None:
    panels = [
        ("1. Ảnh gốc (ICDAR 2015)", scene_img),
        ("2. Lọc nhiễu Bilateral", denoise_image(scene_img, "bilateral", 5)),
        ("3. Biến đổi Gamma (γ=0.6)", gamma_correction(scene_img, 0.6)),
        ("4. LAB-CLAHE (Cục bộ)", apply_clahe_lab(scene_img, 2.5, 8)),
        ("5. Nhị phân hóa Sauvola (Hóa đơn)", sauvola_threshold(receipt_img, 25)),
        ("6. Ảnh âm bản (Negative)", image_negative(to_grayscale(scene_img))),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=300)
    for ax, (title, im) in zip(axes.ravel(), panels):
        if im.ndim == 2:
            ax.imshow(im, cmap="gray")
        else:
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_frequency_figure(tilted_receipt: np.ndarray, out_path: Path) -> None:
    homo = homomorphic_filter(tilted_receipt, gamma_l=0.45, gamma_h=1.7, d0=30.0)
    panels = [
        ("1. Hóa đơn có bóng đổ", tilted_receipt),
        ("2. Phổ biên độ 2D FFT", compute_fft_spectrum(tilted_receipt)),
        ("3. GLPF (Nối nét đứt D0=80)", gaussian_lowpass_join_strokes(tilted_receipt, d0=80.0)),
        ("4. Highboost / Unsharp FFT", unsharp_highboost_frequency(tilted_receipt, d0=35.0, k1=1.0, k2=0.9)),
        ("5. Homomorphic (Khử bóng)", homo),
        ("6. Homomorphic + Sauvola", sauvola_threshold(homo, 25)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=300)
    for ax, (title, im) in zip(axes.ravel(), panels):
        if im.ndim == 2:
            ax.imshow(im, cmap="gray")
        else:
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_geometry_and_mser_figure(tilted_receipt: np.ndarray, scene_img: np.ndarray, form_img: np.ndarray, out_path: Path) -> None:
    warped, quad = detect_and_warp_document(tilted_receipt)
    vis_quad = tilted_receipt.copy()
    if quad is not None:
        cv2.polylines(vis_quad, [quad.astype(np.int32).reshape((-1, 1, 2))], True, (0, 255, 0), 3)

    deskewed, _ = deskew_image(warped)
    detector = MSERDetector()

    res_form = detector.detect(form_img)
    vis_form = form_img.copy()
    for b in res_form.boxes:
        cv2.polylines(vis_form, [b.quad.astype(np.int32).reshape((-1, 1, 2))], True, (0, 200, 0), 2)

    res_scene = detector.detect(scene_img)
    vis_scene = scene_img.copy()
    for b in res_scene.boxes:
        cv2.polylines(vis_scene, [b.quad.astype(np.int32).reshape((-1, 1, 2))], True, (0, 200, 0), 2)

    panels = [
        ("1. Tìm 4 góc tài liệu (Canny)", vis_quad),
        ("2. Sau Warp Perspective + Deskew", apply_clahe_lab(deskewed, 2.0, 8)),
        (f"3. MSER Baseline — FUNSD ({len(res_form.boxes)} boxes)", vis_form),
        (f"4. MSER Baseline — ICDAR 2015 ({len(res_scene.boxes)} boxes)", vis_scene),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=300)
    for ax, (title, im) in zip(axes.ravel(), panels):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = OUTPUTS_DIR / "phase2_dip"
    out_dir.mkdir(parents=True, exist_ok=True)

    scene_img = _pick_first_image(ICDAR15_DIR / "test/images", "jpg")
    form_img = _pick_first_image(FUNSD_DIR / "test/images", "png")
    receipt_img = _pick_first_image(SROIE_DIR / "test/images", "jpg")
    tilted_receipt = _make_tilted_receipt(receipt_img)

    save_spatial_figure(scene_img, receipt_img, out_dir / "fig_phase2_spatial.png")
    save_frequency_figure(tilted_receipt, out_dir / "fig_phase2_frequency.png")
    save_geometry_and_mser_figure(tilted_receipt, scene_img, form_img, out_dir / "fig_phase2_geometry_mser.png")
    print(f"[DONE] Saved Phase 2 DIP & MSER figures to {out_dir}")


if __name__ == "__main__":
    main()
