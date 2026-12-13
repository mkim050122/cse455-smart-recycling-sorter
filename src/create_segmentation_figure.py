"""Create a side-by-side figure of an original image and its segmented version."""

from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]

CATEGORY = "plastic"
IMAGE_STEM = "plastic1"

OUTPUT_PATH = REPO_ROOT / "result" / "figures" / "original_vs_segmented_plastic1.png"


def find_original_image():
    """Find the original image file."""
    original_dir = REPO_ROOT / "data" / "processed" / "trashnet" / CATEGORY

    for extension in [".jpg", ".jpeg", ".png"]:
        candidate = original_dir / f"{IMAGE_STEM}{extension}"
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not find the original image for {CATEGORY}/{IMAGE_STEM}"
    )


def main():
    original_path = find_original_image()
    segmented_path = (
        REPO_ROOT
        / "data"
        / "segmented"
        / "trashnet"
        / CATEGORY
        / f"{IMAGE_STEM}.png"
    )

    if not segmented_path.exists():
        raise FileNotFoundError(
            f"Could not find the segmented image: {segmented_path}"
        )

    original_image = Image.open(original_path).convert("RGB")
    segmented_image = Image.open(segmented_path).convert("RGB")

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(original_image)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(segmented_image)
    axes[1].set_title("Background Segmented")
    axes[1].axis("off")

    fig.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved figure: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()