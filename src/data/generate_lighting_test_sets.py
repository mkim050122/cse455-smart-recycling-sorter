"""Generate fixed brightness variants of the held-out TrashNet images."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageEnhance


LIGHT_LEVELS = {
    "very-dark": 0.50,
    "dark": 0.75,
    "original": 1.00,
    "bright": 1.25,
    "very-bright": 1.50,
}
SPLIT_FIELDS = ("image_path", "label", "split")
MANIFEST_FIELDS = (*SPLIT_FIELDS, "source_image_path", "light_level", "brightness_factor")


def read_test_samples(csv_path):
    with csv_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing_fields = set(SPLIT_FIELDS).difference(reader.fieldnames or ())
        if missing_fields:
            raise ValueError(f"{csv_path} is missing columns: {', '.join(sorted(missing_fields))}")
        samples = [row for row in reader if row["split"] == "test"]
    if not samples:
        raise ValueError(f"{csv_path} contains no test images")
    return samples


def write_manifest(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def generate_lighting_test_sets(csv_path, output_dir):
    samples = read_test_samples(csv_path)
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir} already exists")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    rows_by_level = {level: [] for level in LIGHT_LEVELS}

    # Publish the generated directory only after all images and manifests exist.
    with TemporaryDirectory(prefix=".lighting-test-", dir=output_dir.parent) as temp_dir:
        staged = Path(temp_dir) / "dataset"
        for level, factor in LIGHT_LEVELS.items():
            level_dir = staged / level
            level_dir.mkdir(parents=True)
            if factor != 1.0:
                (level_dir / "images").mkdir()

        for index, sample in enumerate(samples, start=1):
            source_path = Path(sample["image_path"])
            with Image.open(source_path) as image:
                brightness = ImageEnhance.Brightness(image.convert("RGB"))

            for level, factor in LIGHT_LEVELS.items():
                image_path = source_path
                if factor != 1.0:
                    relative_path = Path(level) / "images" / f"{index:04d}.png"
                    brightness.enhance(factor).save(staged / relative_path)
                    image_path = output_dir / relative_path

                rows_by_level[level].append({
                    "image_path": image_path.as_posix(),
                    "label": sample["label"],
                    "split": "test",
                    "source_image_path": sample["image_path"],
                    "light_level": level,
                    "brightness_factor": factor,
                })

        combined = []
        for level, rows in rows_by_level.items():
            write_manifest(staged / level / "test.csv", rows)
            combined.extend(rows)
        write_manifest(staged / "test.csv", combined)
        staged.rename(output_dir)

    return len(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-path", type=Path, default=Path("data/splits/trashnet_splits.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/trashnet-lighting"),
                        help="Directory to create for the variants and manifests.")
    args = parser.parse_args()

    num_samples = generate_lighting_test_sets(args.csv_path, args.output_dir)
    print(f"Saved {num_samples} test samples per level to {args.output_dir}")
    for level, factor in LIGHT_LEVELS.items():
        print(f"  {level} ({factor:.2f}x)  {args.output_dir / level / 'test.csv'}")
    print(f"Combined manifest  {args.output_dir / 'test.csv'}")


if __name__ == "__main__":
    main()
