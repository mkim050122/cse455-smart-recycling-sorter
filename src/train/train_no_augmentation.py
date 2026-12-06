"""Train the baseline model using deterministic resize and normalization."""

import sys
from pathlib import Path

# Allow direct invocation from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.augmentation import build_eval_transform  # noqa: E402
from src.train.train_experiment import parse_training_args, run_experiment  # noqa: E402


def main():
    args = parse_training_args("Train ResNet18 without random augmentation.",
                               "experiments/no-augmentation")
    train_transform, description = build_eval_transform(args.image_size)
    run_experiment(args, train_transform, description)


if __name__ == "__main__":
    main()
