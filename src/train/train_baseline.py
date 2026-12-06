"""Train the baseline ResNet18 waste classifier on TrashNet.

Training uses random resized crops, horizontal flips, and rotations by default.
Use --lighting-augmentation to add brightness and contrast jitter.

Run from the project root:
    python src/train/train_baseline.py            # full training
    python src/train/train_baseline.py --epochs 1 # quick end-to-end check
"""

import sys
from pathlib import Path

# Allow direct invocation from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.augmentation import build_baseline_transform  # noqa: E402
from src.train.train_experiment import parse_training_args, run_experiment  # noqa: E402


def main():
    args = parse_training_args(
        "Train ResNet18 with geometric augmentation and optional lighting jitter.",
        "experiments/baseline",
        allow_lighting_augmentation=True,
    )
    train_transform, description = build_baseline_transform(
        args.image_size, args.crop_scale_min, lighting_augmentation=args.lighting_augmentation,
    )
    run_experiment(args, train_transform, description)


if __name__ == "__main__":
    main()
