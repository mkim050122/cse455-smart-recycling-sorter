from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

DATA_PATH = Path("data/raw/trashnet")
OUTPUT_PATH = Path("result/figures")

CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

IMAGE_WIDTH = 224
IMAGE_HEIGHT = 168
LABEL_HEIGHT = 30
COLUMNS = 3
ROWS = 2

# Create a blank figure
figure = Image.new(
    "RGB",
    (
        COLUMNS * IMAGE_WIDTH,
        ROWS * (IMAGE_HEIGHT + LABEL_HEIGHT)
    ),
    "white"
)

draw = ImageDraw.Draw(figure)

# Add one image from each category
for index, category in enumerate(CLASSES):
    image_path = sorted(
        (DATA_PATH / category).glob("*.jpg")
    )[0]

    with Image.open(image_path) as img:
        image = img.convert("RGB")
        image = image.resize(
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            Image.Resampling.BILINEAR
        )

    x = (index % COLUMNS) * IMAGE_WIDTH
    y = (index // COLUMNS) * (IMAGE_HEIGHT + LABEL_HEIGHT)

    figure.paste(image, (x, y))

    # Add category label below each image
    draw.text(
        (x + 10, y + IMAGE_HEIGHT + 5),
        category.capitalize(),
        fill="black"
    )

# Save the figure
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
figure.save(OUTPUT_PATH / "figure1_dataset_samples.png")

print("Figure 1 saved successfully!")