import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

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