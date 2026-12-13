from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

RAW_PATH = Path("data/raw/trashnet/plastic/plastic1.jpg")
OUTPUT_PATH = Path("result/figures/figure2_preprocessing_v3.png")

# Load the original image
with Image.open(RAW_PATH) as img:
    original = img.convert("RGB")

# Step 1: Resize while keeping the original aspect ratio
resized = original.resize(
    (224, 168),
    Image.Resampling.BILINEAR
)

# Step 2: Add white padding to make a square image
processed = ImageOps.pad(
    original,
    (224, 224),
    method=Image.Resampling.BILINEAR,
    color=(255, 255, 255)
)

# Set up the figure
CELL_WIDTH = 300
CELL_HEIGHT = 300
GAP = 30
LABEL_HEIGHT = 55

figure = Image.new(
    "RGB",
    (CELL_WIDTH * 3 + GAP * 2, CELL_HEIGHT + LABEL_HEIGHT),
    "white"
)

draw = ImageDraw.Draw(figure)

images = [
    (original, "1. Original", "512 x 384"),
    (resized, "2. Resized", "224 x 168"),
    (processed, "3. With padding", "224 x 224")
]

# Display each step in its own panel
for index, (image, label, dimensions) in enumerate(images):
    x = index * (CELL_WIDTH + GAP)

    if index == 0:
        display = image.resize((300, 225), Image.Resampling.BILINEAR)
    elif index == 1:
        display = image.resize((224, 168), Image.Resampling.BILINEAR)
    else:
        display = image.resize((224, 224), Image.Resampling.NEAREST)

    # Center the image within the panel
    image_x = x + (CELL_WIDTH - display.width) // 2
    image_y = (CELL_HEIGHT - display.height) // 2

    figure.paste(display, (image_x, image_y))

    # Draw a border around the displayed image
    draw.rectangle(
        (
            image_x,
            image_y,
            image_x + display.width - 1,
            image_y + display.height - 1
        ),
        outline="black",
        width=2
    )

    # Add step labels
    draw.text((x + 10, CELL_HEIGHT + 5), label, fill="black")
    draw.text((x + 10, CELL_HEIGHT + 25), dimensions, fill="black")

# Save the figure
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
figure.save(OUTPUT_PATH)

print("Figure 2 saved successfully!")