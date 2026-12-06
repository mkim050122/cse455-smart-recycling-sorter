import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# Waste categories
CLASSES = [
  "cardboard",
  "glass",
  "metal",
  "paper",
  "plastic",
  "trash"
]

# Map class names to numeric labels
CLASS_TO_IDX = {
  name: index for index, name in enumerate(CLASSES)
}

class WasteDataset(Dataset):
    def __init__(
        self,
        csv_path="data/splits/trashnet_splits.csv",
        split="train",
        transform=None
    ):
        self.samples = []
        self.transform = transform

        # Load image paths and labels from CSV
        with open(csv_path, "r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            for row in reader:
                if row["split"] == split:
                    self.samples.append(row)

    def __len__(self):
        # Return the number of samples in the dataset
        return len(self.samples)

    def __getitem__(self, index):
        # Get image information from the CSV
        sample = self.samples[index]

        image_path = Path(sample["image_path"])
        label = CLASS_TO_IDX[sample["label"]]

        # Load the image as RGB
        with Image.open(image_path) as img:
            image = img.convert("RGB")

        # Apply image transformations
        if self.transform is not None:
            image = self.transform(image)

        return image, label


def build_training_loaders(args, train_transform, eval_transform, device):
    train_dataset = WasteDataset(args.csv_path, "train", train_transform)
    val_dataset = WasteDataset(args.csv_path, "val", eval_transform)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)
    return train_loader, val_loader


def compute_class_weights(dataset):
    counts = torch.zeros(len(CLASSES))
    for sample in dataset.samples:
        counts[CLASS_TO_IDX[sample["label"]]] += 1
    weights = counts.sum() / (len(CLASSES) * counts)
    return weights, counts
