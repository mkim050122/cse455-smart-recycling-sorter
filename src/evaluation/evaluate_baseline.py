"""Evaluate a trained ResNet18 waste classifier on the TrashNet test split.

Defaults to the best baseline checkpoint and reports
accuracy, macro-F1, weighted F1, top-2 accuracy, per-class
precision/recall/F1, a confusion matrix and expected calibration error.

Run from the project root:
    python src/evaluation/evaluate_baseline.py

Outputs (default result/baseline/):
    metrics.json           all metrics
    predictions.csv        one row per test image with class probabilities
    confusion_matrix.png   confusion matrix with class names on the axes
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# Allow direct invocation from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.augmentation import build_eval_transform  # noqa: E402
from src.data.dataset import CLASSES, WasteDataset  # noqa: E402
from src.helpers.common import (  # noqa: E402
    confusion_matrix,
    expected_calibration_error,
    get_device,
    per_class_metrics,
    top_k_accuracy,
)
from src.model.classifier import build_model  # noqa: E402
from src.output.reports import write_evaluation  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained model on the test split.")
    parser.add_argument("--checkpoint", default="experiments/baseline/best.pt")
    parser.add_argument("--csv-path", default="data/splits/trashnet_splits.csv")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output-dir", default="result/baseline")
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

    # Same val/test transform as training
    eval_transform, _ = build_eval_transform(image_size)
    dataset = WasteDataset(csv_path=args.csv_path, split=args.split, transform=eval_transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)

    model = build_model(train_config, len(class_names), pretrained=False)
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

    write_evaluation(args.output_dir, metrics, dataset.samples, labels, preds, confidences, probs)


if __name__ == "__main__":
    main()
