# TrashNet background segmentation experiment

Training and testing on segmented TrashNet images reached 82.0% accuracy, 9.4 percentage points below training and testing on the original images. Training on segmented images improved accuracy by 10.4 points when the test images were segmented.

## Setup

Both ResNet18 runs start from ImageNet weights and use the same training settings, including seed 42, random crops, horizontal flips, and rotations. Lighting augmentation is off. Each run uses 1,762 training and 376 validation images in its respective format, with a 25-epoch limit and early stopping after six epochs without an improvement in validation macro-F1. The checkpoint with the highest validation macro-F1 is evaluated on both versions of the same 383 held-out images.

The two manifests have identical image IDs, labels, and split assignments. The segmented version uses `u2netp` to remove the background and composites the foreground onto white. Both runs used PyTorch 2.8.0 and torchvision 0.23.0 with ROCm 6.4 on an AMD Radeon RX 6800.

## Test results

| Training images | Test images | Correct / 383 | Accuracy | Macro-F1 | Full metrics |
| --- | --- | ---: | ---: | ---: | --- |
| Original | Original | 350 | 91.4% | 0.909 | [Metrics](original/original/metrics.json) |
| Original | Segmented | 274 | 71.5% | 0.675 | [Metrics](original/segmented/metrics.json) |
| Segmented | Original | 225 | 58.7% | 0.569 | [Metrics](segmented/original/metrics.json) |
| Segmented | Segmented | 314 | 82.0% | 0.803 | [Metrics](segmented/segmented/metrics.json) |

On segmented test inputs, retraining corrected 59 predictions and introduced 19 new errors on the same images, for a net gain of 40 correct predictions. The `trash` class had the largest F1 drop between the two matching pipelines, from 0.864 on original images to 0.683 on segmented images, with 22 examples in the test split.

The result covers one training seed on the fixed TrashNet split and combines the effects of the segmentation mask and the white background fill.

Each evaluation directory contains per-image predictions and a confusion matrix. The comparison CSV records the best checkpoint epoch, validation macro-F1, and test metrics for all four evaluations. [Comparison CSV](comparison.csv) · [Original training history](../../experiments/segmentation/original/history.csv) · [Segmented training history](../../experiments/segmentation/segmented/history.csv)

## Reproduce

From the project root, prepare the original TrashNet images as described in the [project README](../../README.md). The segmented images and manifest are included in the repository.

```bash
original=data/splits/trashnet_splits.csv
segmented=data/splits/trashnet_segmented_splits.csv

for train_data in original segmented; do
    if [ "$train_data" = original ]; then
        train_manifest="$original"
    else
        train_manifest="$segmented"
    fi

    experiment_dir="experiments/segmentation/$train_data"
    python src/train/train_baseline.py --no-lighting-augmentation \
        --csv-path "$train_manifest" --output-dir "$experiment_dir"

    python src/evaluation/evaluate_baseline.py \
        --checkpoint "$experiment_dir/best.pt" --csv-path "$original" \
        --output-dir "result/segmentation/$train_data/original"
    python src/evaluation/evaluate_baseline.py \
        --checkpoint "$experiment_dir/best.pt" --csv-path "$segmented" \
        --output-dir "result/segmentation/$train_data/segmented"
done
```
