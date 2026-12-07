"""Compare geometric and geometric-lighting training across random seeds.

Trains both models with each seed, evaluates every checkpoint on the original,
background-segmented and lighting test sets, then summarizes the results.
A run is not retrained if its best.pt already exists. Evaluation is always redone.

Run from the project root:
    python src/evaluation/run_seed_experiments.py    # full run, 6 trainings

Quick end-to-end check. Use separate folders so that the 1-epoch checkpoints
are not picked up by the full run:
    python src/evaluation/run_seed_experiments.py --epochs 1 --seeds 42 \
        --experiments-dir /tmp/seed-check/experiments --results-dir /tmp/seed-check/result

Outputs (default result/seeds/):
    <model>-seed<seed>/<test-set>/   metrics, predictions and confusion matrix
    summary.csv                      mean and std across seeds
    mcnemar.csv                      geometric vs geometric-lighting, per seed
    erased_segmented_images.csv      images left out of segmented-no-erased

Test sets: test (original split), segmented, segmented-no-erased and
lighting-<level>. segmented-no-erased is the segmented test set without the
images where less than 5% of the pixels are non-white.
"""

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Allow direct invocation from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import CLASS_TO_IDX, CLASSES  # noqa: E402
from src.helpers.common import confusion_matrix, per_class_metrics  # noqa: E402

MODELS = {
    "geometric": "--no-lighting-augmentation",
    "geometric-lighting": "--lighting-augmentation",
}
SPLITS_CSV = Path("data/splits/trashnet_splits.csv")
SEGMENTED_CSV = Path("data/splits/trashnet_segmented_test.csv")
LIGHTING_ROOT = Path("data/processed/trashnet-lighting")
LIGHTING_LEVELS = ["very-dark", "dark", "original", "bright", "very-bright"]

SEGMENTED = "segmented"
SEGMENTED_NO_ERASED = "segmented-no-erased"

# Test sets that are run through evaluate_baseline.py
TEST_SETS = {
    "test": SPLITS_CSV,
    SEGMENTED: SEGMENTED_CSV,
    **{f"lighting-{level}": LIGHTING_ROOT / level / "test.csv" for level in LIGHTING_LEVELS},
}
# segmented-no-erased is computed from the segmented predictions
REPORTED_SETS = ["test", SEGMENTED, SEGMENTED_NO_ERASED,
                 *(f"lighting-{level}" for level in LIGHTING_LEVELS)]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and compare both augmentation settings across seeds.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--results-dir", type=Path, default=Path("result/seeds"))
    parser.add_argument("--min-foreground", type=float, default=0.05,
                        help="Segmented images with a smaller non-white fraction count as erased.")
    return parser.parse_args()


def read_csv(path):
    with open(path, "r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def run_script(script, *options):
    command = [sys.executable, script, *map(str, options)]
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def warn_if_unexpected(run_dir, epochs):
    # best.pt is written during training, so it also exists for interrupted runs
    log_path = run_dir / "train.log"
    if not log_path.exists() or "Outputs saved to" not in log_path.read_text(encoding="utf-8"):
        print(f"WARNING: training in {run_dir} does not look finished. "
              "Delete the folder to retrain.")

    config_path = run_dir / "config.json"
    if config_path.exists():
        trained_epochs = json.loads(config_path.read_text(encoding="utf-8"))["epochs"]
        if trained_epochs != epochs:
            print(f"WARNING: {run_dir} was trained with --epochs {trained_epochs}, not {epochs}.")


def train(model, seed, run_dir, epochs):
    if (run_dir / "best.pt").exists():
        print(f"\nSkipping training, {run_dir / 'best.pt'} already exists")
        warn_if_unexpected(run_dir, epochs)
        return
    run_script("src/train/train_baseline.py", MODELS[model],
               "--seed", seed, "--epochs", epochs, "--output-dir", run_dir)


def find_erased_images(min_foreground):
    """Return segmented images that are almost completely white."""
    erased = []
    for sample in read_csv(SEGMENTED_CSV):
        with Image.open(sample["image_path"]) as img:
            pixels = np.asarray(img.convert("RGB"))
        # A pixel is non-white if any channel is below 255
        fraction = float((pixels < 255).any(axis=2).mean())
        if fraction < min_foreground:
            erased.append({"image_path": sample["image_path"], "label": sample["label"],
                           "non_white_fraction": f"{fraction:.6f}"})
    return erased


def write_filtered_evaluation(result_dir, erased_paths):
    """Recompute the segmented results without the erased images."""
    rows = [row for row in read_csv(result_dir / SEGMENTED / "predictions.csv")
            if row["image_path"] not in erased_paths]
    labels = [CLASS_TO_IDX[row["true_label"]] for row in rows]
    preds = [CLASS_TO_IDX[row["predicted_label"]] for row in rows]
    matrix = confusion_matrix(labels, preds, len(CLASSES))
    per_class, macro_f1, weighted_f1 = per_class_metrics(matrix, CLASSES)

    output_dir = result_dir / SEGMENTED_NO_ERASED
    write_csv(output_dir / "predictions.csv", list(rows[0]), rows)
    metrics = {
        "num_images": len(rows),
        "num_excluded": len(erased_paths),
        "accuracy": float(np.trace(matrix) / matrix.sum()),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "class_names": CLASSES,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_note": "rows = true label, columns = predicted label",
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def summarize(results_dir, seeds):
    rows = []
    for model in MODELS:
        for test_set in REPORTED_SETS:
            runs = []
            for seed in seeds:
                path = results_dir / f"{model}-seed{seed}" / test_set / "metrics.json"
                runs.append(json.loads(path.read_text(encoding="utf-8")))
            values = {
                "accuracy": [run["accuracy"] for run in runs],
                "macro_f1": [run["macro_f1"] for run in runs],
                "glass_f1": [run["per_class"]["glass"]["f1"] for run in runs],
                "metal_f1": [run["per_class"]["metal"]["f1"] for run in runs],
            }
            row = {"model": model, "test_set": test_set,
                   "test_images": runs[0]["num_images"], "num_seeds": len(seeds)}
            for name, scores in values.items():
                row[f"{name}_mean"] = f"{statistics.mean(scores):.6f}"
                # Sample standard deviation, undefined for a single seed
                row[f"{name}_std"] = (
                    f"{statistics.stdev(scores):.6f}" if len(scores) > 1 else "")
            rows.append(row)
    return rows


def exact_mcnemar(only_first, only_second):
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_first + only_second
    tail = sum(math.comb(n, k) for k in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def read_correct(path):
    return {row["image_path"]: row["true_label"] == row["predicted_label"]
            for row in read_csv(path)}


def compare_models(results_dir, seeds):
    rows = []
    for seed in seeds:
        for test_set in REPORTED_SETS:
            geometric, lighting = (
                read_correct(results_dir / f"{model}-seed{seed}" / test_set / "predictions.csv")
                for model in ("geometric", "geometric-lighting"))
            if geometric.keys() != lighting.keys():
                raise ValueError(f"Models were evaluated on different images: {test_set}")
            pairs = [(geometric[path], lighting[path]) for path in geometric]
            only_geometric = pairs.count((True, False))
            only_lighting = pairs.count((False, True))
            rows.append({
                "seed": seed,
                "test_set": test_set,
                "test_images": len(pairs),
                "both_correct": pairs.count((True, True)),
                "only_geometric_correct": only_geometric,
                "only_geometric_lighting_correct": only_lighting,
                "both_wrong": pairs.count((False, False)),
                "p_value": f"{exact_mcnemar(only_geometric, only_lighting):.6g}",
            })
    return rows


def main():
    args = parse_args()
    # Dataset CSVs store paths relative to the project root
    os.chdir(PROJECT_ROOT)
    seeds = list(dict.fromkeys(args.seeds))

    missing = [str(path) for path in TEST_SETS.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing test sets: " + ", ".join(missing))

    erased = find_erased_images(args.min_foreground)
    erased_paths = {row["image_path"] for row in erased}
    print(f"{len(erased)} segmented images are less than "
          f"{args.min_foreground:.0%} non-white")
    write_csv(args.results_dir / "erased_segmented_images.csv",
              ["image_path", "label", "non_white_fraction"], erased)

    for seed in seeds:
        for model in MODELS:
            run_name = f"{model}-seed{seed}"
            run_dir = args.experiments_dir / run_name
            result_dir = args.results_dir / run_name
            train(model, seed, run_dir, args.epochs)
            for test_set, csv_path in TEST_SETS.items():
                run_script("src/evaluation/evaluate_baseline.py",
                           "--checkpoint", run_dir / "best.pt",
                           "--csv-path", csv_path, "--split", "test",
                           "--output-dir", result_dir / test_set)
            write_filtered_evaluation(result_dir, erased_paths)

    summary = summarize(args.results_dir, seeds)
    comparison = compare_models(args.results_dir, seeds)
    print()
    write_csv(args.results_dir / "summary.csv", list(summary[0]), summary)
    write_csv(args.results_dir / "mcnemar.csv", list(comparison[0]), comparison)

    print(f"\n{'model':<19} {'test set':<21} {'images':>6} {'accuracy':>9} {'macro-F1':>9}")
    for row in summary:
        print(f"{row['model']:<19} {row['test_set']:<21} {row['test_images']:>6} "
              f"{float(row['accuracy_mean']):>9.4f} {float(row['macro_f1_mean']):>9.4f}")


if __name__ == "__main__":
    main()
