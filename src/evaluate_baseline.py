"""Evaluate the baseline ResNet18 waste classifier on the TrashNet test split.

Loads the best checkpoint saved by src/train_baseline.py and reports
accuracy, macro-F1, weighted F1, top-2 accuracy, per-class
precision/recall/F1, a confusion matrix and expected calibration error.

Run from the project root:
    python src/evaluate_baseline.py

Outputs (default results/baseline/):
    metrics.json           all metrics
    predictions.csv        one row per test image with class probabilities
    confusion_matrix.png   confusion matrix with class names on the axes
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# Allow "from src... import ..." when run as "python src/evaluate_baseline.py"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import CLASSES, CLASS_TO_IDX, WasteDataset  # noqa: E402
from src.train_baseline import build_model, build_transforms, get_device  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the baseline model on the test split.")
    parser.add_argument("--checkpoint", default="experiments/baseline/best.pt")
    parser.add_argument("--csv-path", default="data/splits/trashnet_splits.csv")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output-dir", default="results/baseline")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--ece-bins", type=int, default=15)
    return parser.parse_args()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for images, labels in loader:
        outputs = model(images.to(device))
        all_probs.append(torch.softmax(outputs, dim=1).cpu())
        all_labels.append(labels)
    return torch.cat(all_probs).numpy(), torch.cat(all_labels).numpy()


def confusion_matrix(labels, preds, num_classes):
    # matrix[true, pred]
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(labels, preds):
        matrix[t, p] += 1
    return matrix


def per_class_metrics(matrix, class_names):
    tp = np.diag(matrix).astype(float)
    predicted = matrix.sum(axis=0).astype(float)
    support = matrix.sum(axis=1).astype(float)

    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)

    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(class_names)
    }
    macro_f1 = float(f1.mean())
    weighted_f1 = float((f1 * support).sum() / support.sum())
    return per_class, macro_f1, weighted_f1


def top_k_accuracy(probs, labels, k):
    top_k = np.argsort(-probs, axis=1)[:, :k]
    return float((top_k == labels[:, None]).any(axis=1).mean())


def expected_calibration_error(confidences, correct, num_bins):
    # Equal-width confidence bins over [0, 1]; ECE = sum over bins of
    # (bin size / total) * |bin accuracy - bin mean confidence|
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    total = len(confidences)
    ece = 0.0
    bins = []

    for i in range(num_bins):
        low, high = edges[i], edges[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(in_bin.sum())

        if count > 0:
            accuracy = float(correct[in_bin].mean())
            confidence = float(confidences[in_bin].mean())
            ece += (count / total) * abs(accuracy - confidence)
        else:
            accuracy, confidence = None, None

        bins.append({
            "lower": float(low),
            "upper": float(high),
            "count": count,
            "accuracy": accuracy,
            "mean_confidence": confidence,
        })

    return float(ece), bins


def save_confusion_matrix_plot(matrix, class_names, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    threshold = matrix.max() / 2 if matrix.max() > 0 else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > threshold else "black")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    device = get_device()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    class_names = checkpoint["class_names"]
    if list(class_names) != list(CLASSES):
        raise ValueError(
            f"Checkpoint classes {class_names} do not match dataset classes {CLASSES}")
    train_config = checkpoint.get("config", {})
    image_size = train_config.get("image_size", 224)
    dropout = train_config.get("dropout", 0.2)
    crop_scale_min = train_config.get("crop_scale_min", 0.7)

    # Same val/test transform as training
    _, eval_transform = build_transforms(image_size, crop_scale_min)
    dataset = WasteDataset(csv_path=args.csv_path, split=args.split, transform=eval_transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)

    model = build_model(len(class_names), dropout)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint} (epoch {checkpoint.get('epoch')})")
    print(f"Evaluating on {args.split} split: {len(dataset)} images")

    probs, labels = predict(model, loader, device)
    preds = probs.argmax(axis=1)
    confidences = probs.max(axis=1)
    correct = (preds == labels).astype(float)

    num_classes = len(class_names)
    matrix = confusion_matrix(labels, preds, num_classes)
    per_class, macro_f1, weighted_f1 = per_class_metrics(matrix, class_names)
    accuracy = float(correct.mean())
    top2 = top_k_accuracy(probs, labels, k=2)
    ece, ece_bins = expected_calibration_error(confidences, correct, args.ece_bins)

    metrics = {
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "split": args.split,
        "num_images": int(len(labels)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "top2_accuracy": top2,
        "ece": ece,
        "ece_num_bins": args.ece_bins,
        "mean_confidence": float(confidences.mean()),
        "per_class": per_class,
        "class_names": list(class_names),
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_note": "rows = true label, columns = predicted label",
        "ece_bins": ece_bins,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    with open(output_dir / "predictions.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "true_label", "predicted_label", "confidence"]
                        + [f"prob_{name}" for name in class_names])
        for sample, label, pred, conf, row in zip(
                dataset.samples, labels, preds, confidences, probs):
            assert CLASS_TO_IDX[sample["label"]] == label
            writer.writerow([sample["image_path"], class_names[label], class_names[pred],
                             f"{conf:.6f}"] + [f"{p:.6f}" for p in row])

    save_confusion_matrix_plot(
        matrix, class_names, output_dir / "confusion_matrix.png",
        title=f"Baseline confusion matrix ({args.split}, n={len(labels)})")

    # Console summary
    print(f"\nAccuracy:       {accuracy:.4f}")
    print(f"Macro-F1:       {macro_f1:.4f}")
    print(f"Weighted F1:    {weighted_f1:.4f}")
    print(f"Top-2 accuracy: {top2:.4f}")
    print(f"ECE ({args.ece_bins} bins):   {ece:.4f}")

    print(f"\n{'class':<10} {'precision':>9} {'recall':>7} {'f1':>7} {'support':>8}")
    for name in class_names:
        m = per_class[name]
        print(f"{name:<10} {m['precision']:>9.4f} {m['recall']:>7.4f} "
              f"{m['f1']:>7.4f} {m['support']:>8d}")

    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(" " * 10 + "".join(f"{name[:8]:>9}" for name in class_names))
    for name, row in zip(class_names, matrix):
        print(f"{name:<10}" + "".join(f"{v:>9d}" for v in row))

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
