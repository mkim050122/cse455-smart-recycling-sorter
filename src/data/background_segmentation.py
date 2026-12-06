"""Generate background-segmented images for the TrashNet test split."""

import csv
from pathlib import Path

from PIL import Image
from rembg import new_session, remove


CSV_PATH = Path("data/splits/trashnet_splits.csv")
OUTPUT_ROOT = Path("data/segmented/trashnet")
OUTPUT_CSV = Path("data/splits/trashnet_segmented_test.csv")


def segment_image(image_path, output_path, session):
    """Remove the image background and replace it with white."""
    with Image.open(image_path) as img:
        image = img.convert("RGB")

    # Remove the background using the pretrained model.
    foreground = remove(image, session=session).convert("RGBA")

    # Replace transparent pixels with a white background.
    background = Image.new("RGBA", foreground.size, "white")
    background.alpha_composite(foreground)

    # Save the segmented image.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    background.convert("RGB").save(output_path)


def main():
    session = new_session("u2netp")

    with open(CSV_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames
        test_samples = [
            row for row in reader if row["split"] == "test"
        ]

    segmented_samples = []

    for index, sample in enumerate(test_samples, start=1):
        image_path = Path(sample["image_path"])
        label = sample["label"]

        output_path = (
            OUTPUT_ROOT / label / f"{image_path.stem}.png"
        )

        # Avoid repeating segmentation for existing images.
        if not output_path.exists():
            segment_image(image_path, output_path, session)

        # Keep the original labels and split information.
        segmented_sample = sample.copy()
        segmented_sample["image_path"] = output_path.as_posix()
        segmented_samples.append(segmented_sample)

        print(f"[{index}/{len(test_samples)}] {output_path}")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(segmented_samples)

    print(f"\nProcessed {len(segmented_samples)} test images.")
    print(f"Saved CSV: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()