"""Train the baseline ResNet18 waste classifier on TrashNet.

The baseline uses only geometric augmentation (random resized crop and
horizontal flip). Photometric and background augmentation are left out on
purpose so the later augmented model can be compared against it under
controlled conditions.

Run from the project root:
    python src/train_baseline.py            # full training
    python src/train_baseline.py --epochs 1 # quick end-to-end check

The test split is not used here.
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

# Allow "from src.dataset import ..." when run as "python src/train_baseline.py"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import CLASSES, CLASS_TO_IDX, WasteDataset  # noqa: E402

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args():
    parser = argparse.ArgumentParser(description="Train the baseline ResNet18 model.")
    parser.add_argument("--csv-path", default="data/splits/trashnet_splits.csv")
    parser.add_argument("--output-dir", default="experiments/baseline")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--freeze-epochs", type=int, default=1,
                        help="Number of initial epochs with the backbone frozen.")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=6,
                        help="Early stopping patience on validation macro-F1.")
    parser.add_argument("--crop-scale-min", type=float, default=0.7)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_transforms(image_size, crop_scale_min):
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(crop_scale_min, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        normalize,
    ])

    return train_transform, eval_transform


def build_model(num_classes, dropout):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model


def set_backbone_trainable(model, trainable):
    for name, param in model.named_parameters():
        if not name.startswith("fc."):
            param.requires_grad = trainable


def compute_class_weights(dataset, num_classes):
    # Inverse-frequency weights: total / (num_classes * class_count)
    counts = torch.zeros(num_classes)
    for sample in dataset.samples:
        counts[CLASS_TO_IDX[sample["label"]]] += 1
    weights = counts.sum() / (num_classes * counts)
    return weights, counts


def build_scheduler(optimizer, steps_per_epoch, warmup_epochs, total_epochs):
    # Linear warmup, then cosine decay to zero, updated every step
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        if total_steps <= warmup_steps:
            return 1.0
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def macro_f1(confusion):
    # confusion[true, pred]
    tp = confusion.diag().float()
    fp = confusion.sum(dim=0).float() - tp
    fn = confusion.sum(dim=1).float() - tp
    denom = 2 * tp + fp + fn
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp(min=1), torch.zeros_like(tp))
    return f1.mean().item()


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        preds = outputs.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        for t, p in zip(labels.cpu(), preds.cpu()):
            confusion[t, p] += 1

    return total_loss / total, correct / total, macro_f1(confusion)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(output_dir / "train.log", "w", encoding="utf-8")

    def log(message):
        print(message)
        log_file.write(message + "\n")
        log_file.flush()

    # Data
    train_transform, eval_transform = build_transforms(args.image_size, args.crop_scale_min)
    train_dataset = WasteDataset(csv_path=args.csv_path, split="train", transform=train_transform)
    val_dataset = WasteDataset(csv_path=args.csv_path, split="val", transform=eval_transform)

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin_memory, generator=generator,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )

    num_classes = len(CLASSES)
    class_weights, class_counts = compute_class_weights(train_dataset, num_classes)

    # Model, loss, optimizer, scheduler
    model = build_model(num_classes, args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    head_params = list(model.fc.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = build_scheduler(optimizer, len(train_loader), args.warmup_epochs, args.epochs)

    # Save hyperparameters
    config = vars(args).copy()
    config.update({
        "model": "resnet18",
        "pretrained_weights": "IMAGENET1K_V1",
        "device": str(device),
        "classes": CLASSES,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "train_class_counts": class_counts.int().tolist(),
        "class_weights": [round(w, 4) for w in class_weights.tolist()],
        "train_augmentation": f"RandomResizedCrop({args.image_size}, scale=({args.crop_scale_min}, 1.0)), "
                              "RandomHorizontalFlip, ImageNet normalization",
        "eval_transform": f"Resize({args.image_size}), ImageNet normalization",
    })
    with open(output_dir / "config.json", "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    log(f"Device: {device}")
    log(f"Train: {len(train_dataset)} images, Val: {len(val_dataset)} images")
    log("Class weights: " + ", ".join(
        f"{name}={w:.3f}" for name, w in zip(CLASSES, class_weights.tolist())))

    # Training loop
    history_path = output_dir / "history.csv"
    history_fields = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                      "val_macro_f1", "backbone_lr", "head_lr", "backbone_frozen", "seconds"]
    with open(history_path, "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow(history_fields)

    best_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        frozen = epoch <= args.freeze_epochs
        set_backbone_trainable(model, not frozen)

        start = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device)
        val_loss, val_acc, val_f1 = evaluate(
            model, val_loader, criterion, device, num_classes)
        seconds = time.time() - start

        backbone_lr = optimizer.param_groups[0]["lr"]
        head_lr = optimizer.param_groups[1]["lr"]

        log(
            f"Epoch {epoch:2d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} macro-F1 {val_f1:.4f} | "
            f"{'frozen ' if frozen else ''}{seconds:.0f}s"
        )

        with open(history_path, "a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow([
                epoch, f"{train_loss:.6f}", f"{train_acc:.6f}", f"{val_loss:.6f}",
                f"{val_acc:.6f}", f"{val_f1:.6f}", f"{backbone_lr:.3e}", f"{head_lr:.3e}",
                int(frozen), f"{seconds:.1f}",
            ])

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": CLASSES,
                "epoch": epoch,
                "val_macro_f1": val_f1,
                "val_acc": val_acc,
                "config": config,
            }, output_dir / "best.pt")
            log(f"  New best val macro-F1 {val_f1:.4f}, checkpoint saved")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                log(f"Early stopping: no improvement for {args.patience} epochs")
                break

    log(f"Best val macro-F1 {best_f1:.4f} at epoch {best_epoch}")
    log(f"Outputs saved to {output_dir}")
    log_file.close()


if __name__ == "__main__":
    main()
