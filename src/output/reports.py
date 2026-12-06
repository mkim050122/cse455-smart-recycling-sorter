"""Write training artifacts and evaluation reports."""

import csv
import json
from pathlib import Path

import numpy as np
import torch


HISTORY_FIELDS = (
    "epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1",
    "backbone_lr", "head_lr", "backbone_frozen", "seconds",
)


class TrainingOutput:
    def __init__(self, config, class_weights):
        self.config = config
        self.class_weights = class_weights
        self.output_dir = Path(config["output_dir"])
        self.history_path = self.output_dir / "history.csv"

    def __enter__(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / "config.json").open("w", encoding="utf-8") as file:
            json.dump(self.config, file, indent=2)
        with self.history_path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(HISTORY_FIELDS)
        self.log_file = (self.output_dir / "train.log").open("w", encoding="utf-8")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.log_file.close()

    def log(self, message):
        print(message)
        self.log_file.write(message + "\n")
        self.log_file.flush()

    def start(self):
        self.log(f"Device: {self.config['device']}")
        self.log(f"Train: {self.config['train_size']} images, Val: {self.config['val_size']} images")
        self.log("Class weights: " + ", ".join(
            f"{name}={weight:.3f}"
            for name, weight in zip(self.config["classes"], self.class_weights)))

    def record_epoch(self, metrics):
        self.log(
            f"Epoch {metrics['epoch']:2d}/{self.config['epochs']} | "
            f"train loss {metrics['train_loss']:.4f} acc {metrics['train_acc']:.4f} | "
            f"val loss {metrics['val_loss']:.4f} acc {metrics['val_acc']:.4f} "
            f"macro-F1 {metrics['val_macro_f1']:.4f} | "
            f"{'frozen ' if metrics['backbone_frozen'] else ''}{metrics['seconds']:.0f}s"
        )
        with self.history_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow([
                metrics["epoch"],
                f"{metrics['train_loss']:.6f}", f"{metrics['train_acc']:.6f}",
                f"{metrics['val_loss']:.6f}", f"{metrics['val_acc']:.6f}",
                f"{metrics['val_macro_f1']:.6f}", f"{metrics['backbone_lr']:.3e}",
                f"{metrics['head_lr']:.3e}", int(metrics["backbone_frozen"]),
                f"{metrics['seconds']:.1f}",
            ])

    def save_checkpoint(self, model, metrics):
        torch.save({
            "model_state_dict": model.state_dict(),
            "class_names": self.config["classes"],
            "epoch": metrics["epoch"],
            "val_macro_f1": metrics["val_macro_f1"],
            "val_acc": metrics["val_acc"],
            "config": self.config,
        }, self.output_dir / "best.pt")
        self.log(f"  New best val macro-F1 {metrics['val_macro_f1']:.4f}, checkpoint saved")

    def finish(self, best_epoch, best_f1, stopped_early):
        if stopped_early:
            self.log(f"Early stopping: no improvement for {self.config['patience']} epochs")
        self.log(f"Best val macro-F1 {best_f1:.4f} at epoch {best_epoch}")
        self.log(f"Outputs saved to {self.output_dir}")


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


def write_evaluation(output_dir, metrics, samples, labels, preds, confidences, probs):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    class_names = metrics["class_names"]
    matrix = np.asarray(metrics["confusion_matrix"])

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "true_label", "predicted_label", "confidence"]
                        + [f"prob_{name}" for name in class_names])
        for sample, label, pred, confidence, row in zip(samples, labels, preds, confidences, probs):
            assert sample["label"] == class_names[label]
            writer.writerow([sample["image_path"], class_names[label], class_names[pred],
                             f"{confidence:.6f}"] + [f"{probability:.6f}" for probability in row])

    save_confusion_matrix_plot(
        matrix, class_names, output_dir / "confusion_matrix.png",
        title=f"Confusion matrix ({metrics['split']}, n={metrics['num_images']})")

    print(f"\nAccuracy:       {metrics['accuracy']:.4f}")
    print(f"Macro-F1:       {metrics['macro_f1']:.4f}")
    print(f"Weighted F1:    {metrics['weighted_f1']:.4f}")
    print(f"Top-2 accuracy: {metrics['top2_accuracy']:.4f}")
    print(f"ECE ({metrics['ece_num_bins']} bins):   {metrics['ece']:.4f}")

    print(f"\n{'class':<10} {'precision':>9} {'recall':>7} {'f1':>7} {'support':>8}")
    for name in class_names:
        m = metrics["per_class"][name]
        print(f"{name:<10} {m['precision']:>9.4f} {m['recall']:>7.4f} "
              f"{m['f1']:>7.4f} {m['support']:>8d}")

    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(" " * 10 + "".join(f"{name[:8]:>9}" for name in class_names))
    for name, row in zip(class_names, matrix):
        print(f"{name:<10}" + "".join(f"{value:>9d}" for value in row))

    print(f"\nResults saved to {output_dir}")
