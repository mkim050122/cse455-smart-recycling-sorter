"""Wire the shared training modules together for each experiment."""

import argparse

from torch import nn

from src.data.augmentation import build_eval_transform
from src.data.dataset import CLASSES, build_training_loaders, compute_class_weights
from src.helpers.common import get_device, set_seed
from src.model.classifier import DEFAULT_DROPOUT, MODEL_NAME, PRETRAINED_WEIGHTS, build_model
from src.output.reports import TrainingOutput
from src.train.loop import train_model


def parse_training_args(description, output_dir, *, allow_lighting_augmentation=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--csv-path", default="data/splits/trashnet_splits.csv")
    parser.add_argument("--output-dir", default=output_dir)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--freeze-epochs", type=int, default=1,
                        help="Number of initial epochs with the backbone frozen.")
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--patience", type=int, default=6,
                        help="Early stopping patience on validation macro-F1.")
    parser.add_argument("--crop-scale-min", type=float, default=0.7,
                        help="Minimum crop scale for experiments that use random crops.")
    if allow_lighting_augmentation:
        parser.add_argument("--lighting-augmentation", action=argparse.BooleanOptionalAction,
                            default=False, help="Jitter training brightness and contrast (default: off).")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def run_experiment(args, train_transform, train_description):
    set_seed(args.seed)
    device = get_device()

    eval_transform, eval_description = build_eval_transform(args.image_size)
    train_loader, val_loader = build_training_loaders(args, train_transform, eval_transform, device)
    class_weights, class_counts = compute_class_weights(train_loader.dataset)
    config = {
        **vars(args),
        "model": MODEL_NAME,
        "pretrained_weights": PRETRAINED_WEIGHTS.name,
        "device": str(device),
        "classes": CLASSES,
        "train_size": len(train_loader.dataset),
        "val_size": len(val_loader.dataset),
        "train_class_counts": class_counts.int().tolist(),
        "class_weights": [round(weight, 4) for weight in class_weights.tolist()],
        "train_augmentation": train_description,
        "eval_transform": eval_description,
    }

    model = build_model(config, len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    with TrainingOutput(config, class_weights.tolist()) as output:
        output.start()
        best_epoch, best_f1, stopped_early = train_model(
            model, train_loader, val_loader, criterion,
            head_parameters=model.fc.parameters(), num_classes=len(CLASSES),
            args=args, device=device, output=output,
        )
        output.finish(best_epoch, best_f1, stopped_early)
