# Waste classifier source code

| Folder | Responsibility |
| --- | --- |
| [`data/`](data/) | Inspect, resize, and split TrashNet images. `dataset.py` loads the splits, and `augmentation.py` builds training and evaluation transforms. |
| [`model/`](model/) | Build ResNet18 from training or checkpoint configuration. |
| [`train/`](train/) | Run the baseline and no-augmentation experiments. `loop.py` trains and validates each epoch, selects checkpoints, and handles early stopping. |
| [`output/`](output/) | Write training logs, checkpoints, metrics, predictions, and plots. |
| [`helpers/`](helpers/) | Compute metrics and provide seed and device utilities. |
| [`evaluation/`](evaluation/) | Evaluate a trained checkpoint on a dataset split. |

Run from the project root after preparing TrashNet.

```bash
python src/train/train_baseline.py --no-lighting-augmentation --output-dir experiments/geometric
python src/train/train_baseline.py --lighting-augmentation --output-dir experiments/geometric-lighting
python src/train/train_no_augmentation.py
```

Both baseline runs use random resized crops, horizontal flips, and random rotations up to 15° in either direction. Lighting augmentation is off by default. Enabling it varies brightness and contrast independently by up to 20% during training. Each run records the applied transforms in `config.json`.

The no-augmentation run writes to `experiments/no-augmentation/` and uses deterministic resize and ImageNet normalization, as do validation and test. Evaluate any run by passing its checkpoint to the shared evaluation script.

```bash
python src/evaluation/evaluate_baseline.py --checkpoint experiments/no-augmentation/best.pt --output-dir result/no-augmentation
```

## Lighting robustness test sets

From the project root, with the TrashNet images prepared, run the generator.

```bash
python src/data/generate_lighting_test_sets.py
```

The generator uses the 383 held-out test images and preserves their waste labels. It applies fixed brightness factors of 0.50 (`very-dark`), 0.75 (`dark`), 1.00 (`original`), 1.25 (`bright`), and 1.50 (`very-bright`) to the prepared RGB images. Shifted variants are saved as PNGs, and the `original` manifest points to the prepared test images.

The default output is `data/processed/trashnet-lighting/`. It contains a combined `test.csv` and a `<level>/test.csv` for each level. Each row records the source image, light level, and brightness factor. Use `--output-dir` with a fresh path for another generation run. Run evaluation from the project root so the manifest paths resolve.

Evaluate each checkpoint on the same per-level manifests to get accuracy and macro-F1 by brightness level. For example, both runs below use the `dark` manifest.

```bash
for model in geometric geometric-lighting; do
    python src/evaluation/evaluate_baseline.py \
        --checkpoint "experiments/$model/best.pt" \
        --csv-path data/processed/trashnet-lighting/dark/test.csv \
        --output-dir "result/lighting/$model/dark"
done
```
