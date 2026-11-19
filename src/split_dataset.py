from pathlib import Path
import random
import csv

# Dataset directories
PROCESSED_PATH = Path("data/processed/trashnet")
SPLITS_PATH = Path("data/splits")

# Waste categories
CLASSES = [
  "cardboard",
  "glass",
  "metal",
  "paper",
  "plastic",
  "trash"
]

# Dataset split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Random seed for reproducibility
RANDOM_SEED = 42

# Exclude duplicate images with conflicting labels
EXCLUDED_IMAGES = {
    "glass389.jpg",
    "plastic332.jpg",
    "glass176.jpg",
    "plastic152.jpg",
    "glass115.jpg",
    "metal91.jpg"
}

# Create the output directory
SPLITS_PATH.mkdir(parents=True, exist_ok=True)

# Store dataset split information
dataset_splits = []

for category in CLASSES:
    folder = PROCESSED_PATH / category

    # Exclude images with conflicting labels
    images = sorted(
        image_path
        for image_path in folder.glob("*.jpg")
        if image_path.name not in EXCLUDED_IMAGES
    )

    # Shuffle images reproducibly
    random.Random(RANDOM_SEED).shuffle(images)

    # Calculate split boundaries
    total_images = len(images)
    train_end = int(total_images * TRAIN_RATIO)
    val_end = train_end + int(total_images * VAL_RATIO)

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    # Record image paths, labels, and splits
    for split_name, split_images in [
        ("train", train_images),
        ("val", val_images),
        ("test", test_images)
    ]:
        for image_path in split_images:
            dataset_splits.append([
                str(image_path).replace("\\", "/"),
                category,
                split_name
            ])

    print(
        f"{category}: "
        f"train={len(train_images)}, "
        f"val={len(val_images)}, "
        f"test={len(test_images)}"
    )

# Save dataset splits to a CSV file
csv_path = SPLITS_PATH / "trashnet_splits.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    # Write column headers
    writer.writerow(["image_path", "label", "split"])

    # Write dataset record
    writer.writerows(dataset_splits)

print(f"\nDataset splits saved to: {csv_path}")
print(f"Total images: {len(dataset_splits)}")
