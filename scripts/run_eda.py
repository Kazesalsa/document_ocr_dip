from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs import FUNSD_DIR, ICDAR15_DIR, OUTPUTS_DIR, SROIE_DIR
from src.data_utils import compute_quad_angle_deg, load_standard_split


def collect_split_stats(name: str, records: list[tuple[str, Path, list]]) -> dict[str, object]:
    widths, heights, channels, formats = [], [], [], Counter()
    valid_boxes, dc_boxes = 0, 0
    word_lens, angles, aspects, areas, boxes_per_img = [], [], [], [], []
    char_counter: Counter[str] = Counter()

    for _, img_path, boxes in records:
        formats[img_path.suffix.lower()] += 1
        img = cv2.imread(str(img_path))
        if img is not None:
            h, w = img.shape[:2]
            c = img.shape[2] if img.ndim == 3 else 1
            widths.append(w)
            heights.append(h)
            channels.append(c)

        boxes_per_img.append(len(boxes))
        for b in boxes:
            if b.dont_care:
                dc_boxes += 1
                continue
            valid_boxes += 1
            word_lens.append(len(b.text))
            angles.append(compute_quad_angle_deg(b.quad))
            x1, y1, x2, y2 = b.bbox
            bw = max(1.0, float(x2 - x1))
            bh = max(1.0, float(y2 - y1))
            aspects.append(bw / bh)
            areas.append(b.area)
            for ch in b.text.lower():
                if ch.isalnum():
                    char_counter[ch] += 1

    res_summary = (
        f"{int(np.median(widths))}x{int(np.median(heights))} "
        f"(min {min(widths)}x{min(heights)}, max {max(widths)}x{max(heights)})"
        if widths
        else "N/A"
    )
    return {
        "name": name,
        "num_images": len(records),
        "formats": ", ".join(f"{k}({v})" for k, v in formats.most_common()),
        "resolution": res_summary,
        "channels": f"{int(np.median(channels))} (RGB)" if channels else "N/A",
        "total_boxes": valid_boxes + dc_boxes,
        "valid_boxes": valid_boxes,
        "dont_care_boxes": dc_boxes,
        "avg_boxes_per_img": round(float(np.mean(boxes_per_img)), 2) if boxes_per_img else 0.0,
        "median_word_len": round(float(np.median(word_lens)), 1) if word_lens else 0.0,
        "skewed_gt5deg_pct": round(100.0 * sum(abs(a) > 5.0 for a in angles) / max(1, len(angles)), 1),
        "_word_lens": word_lens,
        "_angles": angles,
        "_aspects": aspects,
        "_areas": areas,
        "_boxes_per_img": boxes_per_img,
        "_chars": char_counter,
    }


def plot_icdar_distributions(stats: dict[str, object], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), dpi=300)

    axes[0, 0].bar(
        ["Từ đọc được (Valid)", "Vùng bỏ qua (###)"],
        [stats["valid_boxes"], stats["dont_care_boxes"]],
        color=["#2ca02c", "#7f7f7f"],
        width=0.5,
    )
    axes[0, 0].set_title(f"Phân bố nhãn ICDAR 2015 (Tổng = {stats['total_boxes']:,} box)")
    axes[0, 0].set_ylabel("Số lượng vùng chữ")
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.4)

    word_lens = [w for w in stats["_word_lens"] if w <= 22]
    axes[0, 1].hist(word_lens, bins=range(1, 23), color="steelblue", edgecolor="white")
    axes[0, 1].set_title(f"Phân bố độ dài từ (Trung vị = {stats['median_word_len']} ký tự)")
    axes[0, 1].set_xlabel("Số ký tự / từ")
    axes[0, 1].set_ylabel("Tần suất")
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.4)

    angles = [a for a in stats["_angles"] if -60 <= a <= 60]
    axes[1, 0].hist(angles, bins=40, range=(-60, 60), color="darkorange", edgecolor="white")
    axes[1, 0].set_title(f"Phân bố góc nghiêng chữ ({stats['skewed_gt5deg_pct']}% lệch > 5°)")
    axes[1, 0].set_xlabel("Góc nghiêng (độ)")
    axes[1, 0].set_ylabel("Tần suất")
    axes[1, 0].grid(axis="y", linestyle="--", alpha=0.4)

    top_chars = stats["_chars"].most_common(20)
    axes[1, 1].bar([c for c, _ in top_chars], [n for _, n in top_chars], color="teal")
    axes[1, 1].set_title("Top-20 tần suất ký tự (a–z, 0–9)")
    axes[1, 1].set_xlabel("Ký tự")
    axes[1, 1].set_ylabel("Số lần xuất hiện")
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_domain_comparison(all_stats: list[dict[str, object]], out_path: Path) -> None:
    names = [s["name"] for s in all_stats]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=300)

    axes[0].bar(names, [s["avg_boxes_per_img"] for s in all_stats], color=colors, width=0.55)
    axes[0].set_title("Mật độ chữ trung bình (Box / Ảnh)")
    axes[0].set_ylabel("Số vùng chữ / ảnh")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(names, [s["skewed_gt5deg_pct"] for s in all_stats], color=colors, width=0.55)
    axes[1].set_title("Tỷ lệ chữ nghiêng > 5° (%)")
    axes[1].set_ylabel("Tỷ lệ (%)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    area_data = [[np.log10(max(10.0, a)) for a in s["_areas"]] for s in all_stats]
    bp = axes[2].boxplot(area_data, tick_labels=names, patch_artist=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.65)
    axes[2].set_title("Phân bố diện tích vùng chữ (log10 px²)")
    axes[2].set_ylabel("log10(Diện tích px²)")
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_sample_gt_grid(
    dataset_samples: list[tuple[str, list[tuple[str, Path, list]]]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), dpi=300)
    for col, (domain_title, recs) in enumerate(dataset_samples[:3]):
        chosen = recs[:2]
        for row, (stem, img_path, boxes) in enumerate(chosen):
            ax = axes[row, col]
            img = cv2.imread(str(img_path))
            vis = img.copy()
            for b in boxes:
                color = (0, 0, 255) if b.dont_care else (0, 200, 0)
                cv2.polylines(vis, [b.quad.astype(np.int32).reshape((-1, 1, 2))], True, color, 2)
            ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            n_val = sum(not b.dont_care for b in boxes)
            ax.set_title(f"{domain_title} — {stem}\n({n_val} valid / {len(boxes)} total)", fontsize=9.5)
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = OUTPUTS_DIR / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)

    ic_train = load_standard_split(ICDAR15_DIR / "train/images", ICDAR15_DIR / "train/gt")
    ic_val = load_standard_split(ICDAR15_DIR / "val/images", ICDAR15_DIR / "val/gt")
    ic_test = load_standard_split(ICDAR15_DIR / "test/images", ICDAR15_DIR / "test/gt")
    funsd_test = load_standard_split(FUNSD_DIR / "test/images", FUNSD_DIR / "test/gt")
    sroie_test = load_standard_split(SROIE_DIR / "test/images", SROIE_DIR / "test/gt")

    ic_all = ic_train + ic_val + ic_test
    stats_rows = [
        collect_split_stats("ICDAR 2015 (Train 70%)", ic_train),
        collect_split_stats("ICDAR 2015 (Val 15%)", ic_val),
        collect_split_stats("ICDAR 2015 (Test 15%)", ic_test),
        collect_split_stats("ICDAR 2015 (Total)", ic_all),
        collect_split_stats("FUNSD (Test — Giấy tờ)", funsd_test),
        collect_split_stats("SROIE 2019 (Test — Hóa đơn)", sroie_test),
    ]

    public_cols = [
        "name",
        "num_images",
        "formats",
        "resolution",
        "channels",
        "total_boxes",
        "valid_boxes",
        "dont_care_boxes",
        "avg_boxes_per_img",
        "median_word_len",
        "skewed_gt5deg_pct",
    ]
    df = pd.DataFrame([{k: r[k] for k in public_cols} for r in stats_rows])
    df.to_csv(out_dir / "dataset_summary.csv", index=False)
    md_lines = [
        "| " + " | ".join(public_cols) + " |",
        "| " + " | ".join(["---"] * len(public_cols)) + " |",
    ]
    for _, row in df.iterrows():
        md_lines.append("| " + " | ".join(str(row[c]) for c in public_cols) + " |")
    (out_dir / "dataset_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n=== DATASET SUMMARY (PHASE 1 EDA) ===")
    print(df.to_string(index=False))

    ic_total_stats = stats_rows[3]
    plot_icdar_distributions(ic_total_stats, out_dir / "fig_icdar2015_distributions.png")
    plot_domain_comparison(
        [
            {**stats_rows[3], "name": "ICDAR 2015\n(Biển hiệu)"},
            {**stats_rows[4], "name": "FUNSD\n(Giấy tờ)"},
            {**stats_rows[5], "name": "SROIE 2019\n(Hóa đơn)"},
        ],
        out_dir / "fig_dataset_comparison.png",
    )
    plot_sample_gt_grid(
        [
            ("ICDAR 2015", ic_test),
            ("FUNSD", funsd_test),
            ("SROIE 2019", sroie_test),
        ],
        out_dir / "fig_dataset_samples_gt.png",
    )
    print(f"\n[DONE] Saved EDA tables & 300-DPI figures to {out_dir}")


if __name__ == "__main__":
    main()
