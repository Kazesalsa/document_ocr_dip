"""Fine-tune PyTorch CRNN (+ CTC) on ICDAR 2015 word crops (designed for Google Colab GPU).

Reads standardized crops produced by SV 1 (`scripts/prepare_data.py`):
    - `data/crnn_crops/train_labels.tsv`
    - `data/crnn_crops/val_labels.tsv`

Outputs:
    - Best weights checkpoint: `weights/crnn_finetuned.pth`
    - Epoch metrics CSV:       `outputs/crnn_training_history.csv`
    - 300-DPI report figure:   `outputs/crnn_training_curves.png`
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import CRNN_CROPS_DIR, OUTPUTS_DIR, RecognizerConfig  # noqa: E402
from src.recognizers.crnn_pytorch import (  # noqa: E402
    CRNNNet,
    CTCLabelConverter,
    preprocess_crnn_roi,
)

_SYNTHETIC_VOCAB = [
    "open", "exit", "stop", "sale", "cafe", "hotel", "bank", "shop", "food",
    "park", "free", "wifi", "menu", "cash", "total", "price", "date", "time",
    "street", "road", "avenue", "center", "station", "market", "coffee",
    "bakery", "cinema", "school", "office", "center", "north", "south",
    "east", "west", "floor", "room", "gate", "line", "express", "service",
    "invoice", "receipt", "number", "amount", "change", "tax", "subtotal",
    "welcome", "closed", "hours", "daily", "monday", "friday", "sunday",
    "2024", "2025", "2026", "24h", "100", "500", "999", "no1", "tel",
]

_CV2_FONTS = [
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_PLAIN,
]


def _ctc_min_steps(encoded: list[int]) -> int:
    """Minimum CTC time steps required to represent `encoded` including mandatory blanks."""
    if not encoded:
        return 0
    duplicates = sum(1 for i in range(1, len(encoded)) if encoded[i] == encoded[i - 1])
    return len(encoded) + duplicates


def _augment_roi(gray: np.ndarray, rng: random.Random) -> np.ndarray:
    """Lightweight scene/document augmentation to reduce overfitting on small ICDAR crops."""
    img = gray.astype(np.float32)

    # Brightness & contrast jitter
    alpha = rng.uniform(0.75, 1.25)
    beta = rng.uniform(-22.0, 22.0)
    img = np.clip(img * alpha + beta, 0.0, 255.0)

    # Random polarity flip (light text on dark signboard)
    if rng.random() < 0.15:
        img = 255.0 - img

    out = img.astype(np.uint8)

    # Mild rotation (+/- 3.5 deg)
    if rng.random() < 0.4:
        h, w = out.shape[:2]
        angle = rng.uniform(-3.5, 3.5)
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Mild blur or Gaussian noise
    r = rng.random()
    if r < 0.2:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    elif r < 0.4:
        sigma = rng.uniform(3.0, 10.0)
        noise = np.random.normal(0.0, sigma, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    return out


class CRNNCropDataset(Dataset):
    """Dataset backed by SV 1's `<split>_labels.tsv` word crops."""

    def __init__(
        self,
        crops_root: Path,
        tsv_path: Path,
        converter: CTCLabelConverter,
        img_height: int = 32,
        img_width: int = 100,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.crops_root = Path(crops_root)
        self.converter = converter
        self.img_height = img_height
        self.img_width = img_width
        self.augment = augment
        self.rng = random.Random(seed)
        self.max_steps = CRNNNet.sequence_length_for_width(img_width)

        self.samples: list[tuple[Path, str]] = []
        if not Path(tsv_path).exists():
            raise FileNotFoundError(f"Khong tim thay file nhan: {tsv_path}")

        with open(tsv_path, encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.rstrip("\r\n")
                if not line or "\t" not in line:
                    continue
                rel_path, raw_text = line.split("\t", maxsplit=1)
                cleaned = converter.clean_text(raw_text)
                if not cleaned:
                    continue
                encoded = converter.encode_single(cleaned)
                if _ctc_min_steps(encoded) > self.max_steps:
                    continue
                img_path = self.crops_root / rel_path
                if img_path.exists():
                    self.samples.append((img_path, cleaned))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        img_path, label = self.samples[idx]
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.full((self.img_height, self.img_width), 128, dtype=np.uint8)
        if self.augment:
            img = _augment_roi(img, self.rng)
        tensor, _ = preprocess_crnn_roi(img, self.img_height, self.img_width)
        return tensor, label


class SyntheticWordDataset(Dataset):
    """On-the-fly synthetic word generator for fast CTC warm-start before real fine-tuning."""

    def __init__(
        self,
        num_samples: int,
        converter: CTCLabelConverter,
        img_height: int = 32,
        img_width: int = 100,
        seed: int = 42,
    ) -> None:
        self.num_samples = max(0, int(num_samples))
        self.converter = converter
        self.img_height = img_height
        self.img_width = img_width
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        rng = random.Random(self.seed + idx * 1009)
        if rng.random() < 0.45:
            word = rng.choice(_SYNTHETIC_VOCAB)
        else:
            length = rng.randint(2, 9)
            word = "".join(rng.choice(self.converter.alphabet) for _ in range(length))

        display_word = word.upper() if rng.random() < 0.5 else word
        bg_val = rng.randint(180, 255)
        fg_val = rng.randint(0, 75)
        if rng.random() < 0.25:
            bg_val, fg_val = fg_val, bg_val

        font = rng.choice(_CV2_FONTS)
        scale = rng.uniform(0.7, 1.3)
        thickness = rng.randint(1, 2)
        (tw, th), baseline = cv2.getTextSize(display_word, font, scale, thickness)

        pad_x = rng.randint(6, 16)
        pad_y = rng.randint(6, 14)
        canvas = np.full((th + baseline + 2 * pad_y, tw + 2 * pad_x), bg_val, dtype=np.uint8)
        cv2.putText(
            canvas,
            display_word,
            (pad_x, pad_y + th),
            font,
            scale,
            int(fg_val),
            thickness,
            cv2.LINE_AA,
        )
        canvas = _augment_roi(canvas, rng)
        tensor, _ = preprocess_crnn_roi(canvas, self.img_height, self.img_width)
        return tensor, self.converter.clean_text(word)


def _collate_batch(batch: list[tuple[torch.Tensor, str]]) -> tuple[torch.Tensor, list[str]]:
    images = torch.stack([item[0] for item in batch], dim=0)
    labels = [item[1] for item in batch]
    return images, labels


@dataclass
class EpochMetrics:
    phase: str
    epoch: int
    train_loss: float
    val_loss: float
    val_word_acc: float
    val_cer: float
    lr: float


def compute_cer(predictions: list[str], targets: list[str]) -> float:
    total_edits = 0
    total_chars = 0
    for pred, gt in zip(predictions, targets):
        total_edits += int(Levenshtein.distance(pred, gt))
        total_chars += max(len(gt), 1)
    return float(total_edits / total_chars) if total_chars > 0 else 0.0


@torch.no_grad()
def evaluate_crnn(
    model: CRNNNet,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    converter: CTCLabelConverter,
    device: torch.device,
) -> tuple[float, float, float]:
    """Return (val_loss, val_word_accuracy, val_cer)."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_preds: list[str] = []
    all_targets: list[str] = []

    for images, labels in loader:
        images = images.to(device)
        targets, target_lengths = converter.encode_batch(labels)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)

        logits = model(images)  # (T, B, C)
        log_probs = F.log_softmax(logits, dim=2)
        input_lengths = torch.full(
            size=(images.size(0),),
            fill_value=logits.size(0),
            dtype=torch.long,
            device=device,
        )
        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        if torch.isfinite(loss):
            total_loss += float(loss.item())
            n_batches += 1

        decoded = converter.decode_greedy(logits)
        all_preds.extend(text for text, _ in decoded)
        all_targets.extend(labels)

    avg_loss = total_loss / max(n_batches, 1)
    correct = sum(1 for p, g in zip(all_preds, all_targets) if p == g)
    word_acc = float(correct / max(len(all_targets), 1))
    cer = compute_cer(all_preds, all_targets)
    return avg_loss, word_acc, cer


def _train_one_epoch(
    model: CRNNNet,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    optimizer: torch.optim.Optimizer,
    converter: CTCLabelConverter,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
    desc: str,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0

    for images, labels in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=(device.type == "cuda"))
        targets, target_lengths = converter.encode_batch(labels)
        targets = targets.to(device, non_blocking=(device.type == "cuda"))
        target_lengths = target_lengths.to(device, non_blocking=(device.type == "cuda"))

        optimizer.zero_grad(set_to_none=True)

        if use_amp and scaler is not None:
            with torch.amp.autocast("cuda"):
                logits = model(images)
            # CTCLoss requires float32 for numerical stability
            log_probs = F.log_softmax(logits.float(), dim=2)
            input_lengths = torch.full(
                (images.size(0),), logits.size(0), dtype=torch.long, device=device
            )
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            log_probs = F.log_softmax(logits, dim=2)
            input_lengths = torch.full(
                (images.size(0),), logits.size(0), dtype=torch.long, device=device
            )
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        total_loss += float(loss.item())
        n_batches += 1

    return total_loss / max(n_batches, 1)


def save_training_artifacts(
    history: list[EpochMetrics],
    history_csv: Path,
    plot_path: Path,
) -> None:
    """Save epoch metrics CSV and 300-DPI Loss & Accuracy figure for the report."""
    history_csv.parent.mkdir(parents=True, exist_ok=True)
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["phase", "epoch", "train_loss", "val_loss", "val_word_acc", "val_cer", "lr"]
    with open(history_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(asdict(row))

    finetune_rows = [r for r in history if r.phase == "finetune"] or history
    if not finetune_rows:
        return

    epochs = [r.epoch for r in finetune_rows]
    train_losses = [r.train_loss for r in finetune_rows]
    val_losses = [r.val_loss for r in finetune_rows]
    val_accs = [r.val_word_acc * 100.0 for r in finetune_rows]
    val_char_accs = [(1.0 - r.val_cer) * 100.0 for r in finetune_rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(epochs, train_losses, marker="o", markersize=3, label="Train CTC Loss", linewidth=2)
    axes[0].plot(epochs, val_losses, marker="s", markersize=3, label="Val CTC Loss", linewidth=2)
    axes[0].set_title("CRNN (+ CTC) Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CTC Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(epochs, val_accs, marker="o", markersize=3, label="Val Word Accuracy (%)", linewidth=2)
    axes[1].plot(
        epochs,
        val_char_accs,
        marker="^",
        markersize=3,
        label="Val Char Accuracy (1 - CER) (%)",
        linewidth=2,
    )
    axes[1].set_title("CRNN Validation Accuracy on ICDAR 2015")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)


def train_crnn(
    crops_dir: Path,
    output_weights: Path,
    history_csv: Path,
    plot_path: Path,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    hidden_size: int = 256,
    pretrain_synthetic: int = 0,
    pretrain_epochs: int = 0,
    resume_path: Path | None = None,
    device_name: str = "auto",
    num_workers: int = 2,
    seed: int = 42,
    augment: bool = True,
) -> list[EpochMetrics]:
    """Run optional synthetic warm-start and ICDAR 2015 fine-tuning."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    use_amp = device.type == "cuda"

    rec_cfg = RecognizerConfig(name="crnn_pytorch")
    converter = CTCLabelConverter(alphabet=rec_cfg.crnn_alphabet)
    img_h = rec_cfg.crnn_img_height
    img_w = rec_cfg.crnn_img_width

    train_ds = CRNNCropDataset(
        crops_dir,
        crops_dir / "train_labels.tsv",
        converter=converter,
        img_height=img_h,
        img_width=img_w,
        augment=augment,
        seed=seed,
    )
    val_ds = CRNNCropDataset(
        crops_dir,
        crops_dir / "val_labels.tsv",
        converter=converter,
        img_height=img_h,
        img_width=img_w,
        augment=False,
        seed=seed,
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(
            f"Dataset rong (train={len(train_ds)}, val={len(val_ds)}). "
            f"Hay kiem tra thu muc crops: {crops_dir}"
        )

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        collate_fn=_collate_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        collate_fn=_collate_batch,
    )

    model = CRNNNet(num_classes=converter.num_classes, hidden_size=hidden_size).to(device)
    if resume_path is not None and Path(resume_path).exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        print(f"[RESUME] Loaded checkpoint from {resume_path}")

    criterion = nn.CTCLoss(blank=converter.blank_idx, zero_infinity=True)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    history: list[EpochMetrics] = []

    print(
        f"[CRNN Train] Device={device} | Train={len(train_ds)} | Val={len(val_ds)} | "
        f"Pretrain={pretrain_synthetic}x{pretrain_epochs} | Finetune={epochs} epochs"
    )

    # Phase A (optional): Synthetic warm-start to stabilize CTC alignment
    if pretrain_synthetic > 0 and pretrain_epochs > 0:
        synth_ds = SyntheticWordDataset(
            num_samples=pretrain_synthetic,
            converter=converter,
            img_height=img_h,
            img_width=img_w,
            seed=seed,
        )
        synth_loader = DataLoader(
            synth_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_mem,
            collate_fn=_collate_batch,
        )
        pre_opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        for ep in range(1, pretrain_epochs + 1):
            tr_loss = _train_one_epoch(
                model, synth_loader, criterion, pre_opt, converter, device, scaler, use_amp,
                desc=f"Pretrain {ep}/{pretrain_epochs}",
            )
            va_loss, va_acc, va_cer = evaluate_crnn(model, val_loader, criterion, converter, device)
            history.append(EpochMetrics("pretrain", ep, tr_loss, va_loss, va_acc, va_cer, lr))
            print(
                f"  [Pretrain {ep:02d}/{pretrain_epochs}] "
                f"loss={tr_loss:.4f} | val_loss={va_loss:.4f} | val_acc={va_acc*100:.2f}% | CER={va_cer:.4f}"
            )

    # Phase B: Fine-tune on ICDAR 2015 crops
    finetune_lr = lr * 0.5 if (pretrain_synthetic > 0 and pretrain_epochs > 0) else lr
    optimizer = torch.optim.AdamW(model.parameters(), lr=finetune_lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)

    best_score = (-1.0, -float("inf"))  # (val_word_acc, -val_cer)
    output_weights.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        tr_loss = _train_one_epoch(
            model, train_loader, criterion, optimizer, converter, device, scaler, use_amp,
            desc=f"Finetune {ep}/{epochs}",
        )
        va_loss, va_acc, va_cer = evaluate_crnn(model, val_loader, criterion, converter, device)
        scheduler.step()

        history.append(EpochMetrics("finetune", ep, tr_loss, va_loss, va_acc, va_cer, current_lr))
        print(
            f"  [Epoch {ep:02d}/{epochs}] lr={current_lr:.5f} | "
            f"train_loss={tr_loss:.4f} | val_loss={va_loss:.4f} | "
            f"val_acc={va_acc*100:.2f}% | val_cer={va_cer:.4f}"
        )

        score = (va_acc, -va_cer)
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "alphabet": converter.alphabet,
                    "img_height": img_h,
                    "img_width": img_w,
                    "hidden_size": hidden_size,
                    "epoch": ep,
                    "best_val_acc": va_acc,
                    "best_val_cer": va_cer,
                },
                output_weights,
            )

    save_training_artifacts(history, history_csv, plot_path)
    print(f"[DONE] Best weights saved to: {output_weights}")
    print(f"[DONE] History CSV saved to:  {history_csv}")
    print(f"[DONE] Curves PNG saved to:   {plot_path}")
    return history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune PyTorch CRNN (+ CTC) on ICDAR 2015 crops.")
    parser.add_argument("--crops-dir", type=Path, default=CRNN_CROPS_DIR)
    parser.add_argument(
        "--output-weights",
        type=Path,
        default=RecognizerConfig().crnn_pytorch_weights,
    )
    parser.add_argument(
        "--history-csv",
        type=Path,
        default=OUTPUTS_DIR / "crnn_training_history.csv",
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=OUTPUTS_DIR / "crnn_training_curves.png",
    )
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--pretrain-synthetic", type=int, default=0)
    parser.add_argument("--pretrain-epochs", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augment", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_crnn(
        crops_dir=args.crops_dir,
        output_weights=args.output_weights,
        history_csv=args.history_csv,
        plot_path=args.plot_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden_size=args.hidden_size,
        pretrain_synthetic=args.pretrain_synthetic,
        pretrain_epochs=args.pretrain_epochs,
        resume_path=args.resume,
        device_name=args.device,
        num_workers=args.num_workers,
        seed=args.seed,
        augment=not args.no_augment,
    )


if __name__ == "__main__":
    main()
