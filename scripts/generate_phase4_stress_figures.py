from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs import ICDAR15_DIR, OUTPUTS_DIR
from src.evaluation.perturbations import (
    perturb_brightness_gamma,
    perturb_downscale,
    perturb_gaussian_noise,
    perturb_motion_blur,
    perturb_rotation,
)


def main() -> None:
    out_dir = OUTPUTS_DIR / "phase4_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs = sorted((ICDAR15_DIR / "test/images").glob("*.jpg"))
    if not imgs:
        raise FileNotFoundError(f"No test images found in {ICDAR15_DIR / 'test/images'}")
    img = cv2.imread(str(imgs[1] if len(imgs) > 1 else imgs[0]))
    rot_img, _ = perturb_rotation(img, 20.0)

    panels = [
        ("1. Ảnh gốc (ICDAR 2015)", img),
        ("2. Thiếu sáng (Gamma=2.2)", perturb_brightness_gamma(img, 2.2)),
        ("3. Nhiễu Gaussian (σ=30)", perturb_gaussian_noise(img, 30.0)),
        ("4. Mờ chuyển động (k=9)", perturb_motion_blur(img, 9)),
        ("5. Xoay góc (20°)", rot_img),
        ("6. Giảm phân giải (35%)", perturb_downscale(img, 0.35)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.8), dpi=300)
    for ax, (title, im) in zip(axes.ravel(), panels):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    out_path = out_dir / "fig_stress_perturbations.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] Saved stress perturbations visual -> {out_path}")


if __name__ == "__main__":
    main()
