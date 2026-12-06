from pathlib import Path
from PIL import Image, ImageOps

# Dataset directories
RAW_PATH = Path("data/raw/trashnet")
PROCESSED_PATH = Path("data/processed/trashnet")

# Target image size
IMAGE_SIZE = (224, 224)

# Waste categories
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
    input_folder = RAW_PATH / category
    output_folder = PROCESSED_PATH / category

    # Create the output directory if it does not exist
    output_folder.mkdir(parents=True, exist_ok=True)

    images = sorted(input_folder.glob("*.jpg"))

    for image_path in images:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
        
            # Resize while preserving the original aspect ratio
            image = ImageOps.pad(
                image,
                IMAGE_SIZE,
                method=Image.Resampling.BILINEAR,
                color=(255, 255, 255)
            )

            output_path = output_folder / image_path.name
            image.save(output_path)

        total += 1

    print(f"{category}: {len(images)} images processed")

print(f"\nTotal processed images: {total}")