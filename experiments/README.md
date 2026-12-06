Baseline and data augmentation experiments will be documented here.

## Baseline Model

The baseline is an ImageNet-pretrained ResNet18 fine-tuned on the TrashNet
training split. It is the reference point for the augmented model.

Augmentation is **geometric only** (random resized crop and horizontal flip)
on purpose. The augmented model adds brightness, contrast, color and
background augmentation. Keeping those out of the baseline means any
difference between the two models comes from that augmentation alone, so the
comparison is fair.

### Setup

| Setting | Value |
|---|---|
| Model | ResNet18, ImageNet weights (`IMAGENET1K_V1`) |
| Classifier head | Dropout 0.2 + Linear (512 → 6) |
| Input size | 224 x 224 |
| Train augmentation | RandomResizedCrop(224, scale=(0.7, 1.0)), RandomHorizontalFlip, ImageNet normalization |
| Val/test transform | Resize(224), ImageNet normalization |
| Optimizer | AdamW, weight decay 1e-4 |
| Learning rate | 1e-4 backbone, 1e-3 head |
| Schedule | 1 warmup epoch, then cosine decay |
| Backbone freezing | Frozen for the first epoch (head only) |
| Loss | Class-weighted cross entropy (trash weight 3.09) |
| Batch size | 32 |
| Epochs | Up to 25, early stopping on val macro-F1 (patience 6) |
| Seed | 42 |
| Data | 1,762 train / 376 val / 383 test images |

Training stopped early after 23 epochs. The best validation macro-F1 was
**0.907** at epoch 17, and that checkpoint is the one evaluated below.

### How to Run

Run from the project root after preparing the dataset (see the main README).

```bash
# Train (writes experiments/baseline/best.pt, history.csv, config.json, train.log)
python src/train/train_baseline.py

# Quick end-to-end check
python src/train/train_baseline.py --epochs 1

# Evaluate the best checkpoint on the test split
python src/evaluation/evaluate_baseline.py --output-dir result/baseline
```

Evaluation writes `metrics.json`, `predictions.csv` (per-image predictions
and class probabilities) and `confusion_matrix.png` to `result/baseline/`.

### Test Results

Test split, 383 images.

| Metric | Value |
|---|---:|
| Accuracy | 0.896 |
| Macro-F1 | 0.898 |
| Weighted F1 | 0.897 |
| Top-2 accuracy | 0.990 |
| ECE (15 bins) | 0.068 |

The mean confidence is 0.958 while accuracy is 0.896, so the model is
somewhat overconfident. This matters because the tool shows users a
confidence score. 16 of the 40 test errors had a confidence of 0.95 or higher.

### Per-Class Results

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Cardboard | 0.949 | 0.918 | 0.933 | 61 |
| Glass | 0.880 | 0.868 | 0.874 | 76 |
| Metal | 0.765 | 0.839 | 0.800 | 62 |
| Paper | 0.933 | 0.922 | 0.927 | 90 |
| Plastic | 0.930 | 0.917 | 0.923 | 72 |
| Trash | 0.952 | 0.909 | 0.930 | 22 |

### Confusion Matrix Observations

![Baseline confusion matrix](../result/baseline/confusion_matrix.png)

1. **Glass and metal are the main source of errors.** 9 glass images were
   predicted as metal and 7 metal images as glass. That is 16 of the 40 test
   errors, and it gives metal the lowest F1 (0.80). Both materials are shiny
   and reflective, so this pair is a good one to watch under lighting changes.
2. **Cardboard is mistaken for paper, rarely the other way around.** All 5
   cardboard errors were predicted as paper, while only 1 paper image was
   predicted as cardboard.
3. **Trash does well, but its numbers are uncertain.** Trash has the fewest
   images (95 train, 22 test). With class weighting it reaches 0.909 recall
   and 0.930 F1, and both of its errors were predicted as metal. With only 22
   test images, one more mistake changes recall by about 4.5 points, so these
   numbers should be read with care.
