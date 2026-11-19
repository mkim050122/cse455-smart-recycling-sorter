from pathlib import Path

DATASET_PATH = Path("data/raw/trashnet")

CLASSES = [
  "cardboard",
  "glass",
  "metal",
  "paper",
  "plastic",
  "trash"
]

total = 0

for category in CLASSES:
    folder = DATASET_PATH / category
    images = list(folder.glob("*.jpg"))

    count = len(images)
    total += count

    print(f"{category}: {count} images")

print(f"\nTotal images: {total}")
from PIL import Image

print("\nImage Size Check")

for category in CLASSES:
    folder = DATASET_PATH / category
    images = list(folder.glob("*.jpg"))

    if images:
        with Image.open(images[0]) as img:
            print(f"{category}: {img.width} x {img.height}")

print("\nChecking all images...")

valid_count = 0
invalid_count = 0

for category in CLASSES:
    folder = DATASET_PATH / category
    images = list(folder.glob("*.jpg"))

    for image_path in images:
        try:
            with Image.open(image_path) as img:
                img.verify()
            valid_count += 1
        except Exception as e:
            print(f"Invalid image: {image_path} ({e})")
            invalid_count += 1

print(f"\nValid images: {valid_count}")
print(f"Invalid images: {invalid_count}")
