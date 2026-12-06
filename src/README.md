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
python src/train/train_baseline.py
python src/train/train_no_augmentation.py
```

The baseline uses random resized crops and horizontal flips. The ablation uses a deterministic resize with the same normalization and training defaults. The scripts write to `experiments/baseline/` and `experiments/no-augmentation/`, respectively.

Evaluate the ablation checkpoint with the shared evaluation workflow.

```bash
python src/evaluation/evaluate_baseline.py --checkpoint experiments/no-augmentation/best.pt --output-dir result/no-augmentation
```
