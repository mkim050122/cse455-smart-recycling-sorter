
# Smart Recycling Sorter

## CSE 455 Final Project — Autumn 2026

### Team
Group 5

- Junwoo Baek
- Nitya Kakulamarri
- Minseo Kim
- Jong-Hyun Lee

## Project Overview

We aim to develop a computer vision-based smart recycling
sorter that classifies waste materials under challenging
visual conditions.

Our research focuses on how lighting variation and
background clutter affect classification performance,
and whether targeted data augmentation can improve
model robustness.

## Project Goals

- Classify waste into material categories
- Provide classification confidence scores
- Map predictions to predefined disposal categories
- Compare baseline and augmented models
- Evaluate robustness under different lighting and
  background conditions

## Project Structure

- data/ : Dataset information
- src/ : Source code
- experiments/ : Model experiments
- app/ : Demonstration
- result/ : Evaluation results

## Dataset Preparation

### Dataset

**Dataset Source:** [TrashNet](https://github.com/garythung/trashnet)

**Authors:** Gary Thung and Mindy Yang

**Download:** [dataset-resized.zip](https://github.com/garythung/trashnet/blob/master/data/dataset-resized.zip)

The original TrashNet dataset contains 2,527 images across
six waste categories. We use the resized version (512 x 384)
and preprocess the images to 224 x 224 for model training.

We use the TrashNet dataset for waste classification.

The dataset contains six categories:
- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

After removing six images involved in duplicate pairs with
conflicting labels, the final dataset contains 2,521 images.

### Preprocessing

All images are:
- Converted to RGB
- Resized to 224 x 224 pixels
- Padded to preserve the original aspect ratio
- Saved in `data/processed/trashnet/`

### Dataset Splits

We use a fixed random seed (42) for reproducibility.

| Split | Images |
|---|---:|
| Training | 1,762 |
| Validation | 376 |
| Test | 383 |
| Total | 2,521 |

The dataset split information is stored in
`data/splits/trashnet_splits.csv`.

### Dataset Loader

The PyTorch dataset loader is implemented in
`src/data/dataset.py`.

Example usage:

```python
from src.data.dataset import WasteDataset
from torch.utils.data import DataLoader
from torchvision import transforms

dataset = WasteDataset(
    split="train",
    transform=transforms.ToTensor()
)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)
```

## Dataset Setup

The image files are not included in this GitHub repository.

### 1. Download TrashNet

Download `dataset-resized.zip` from:

https://github.com/garythung/trashnet

Extract the ZIP file and copy the six category folders into
`data/raw/trashnet/`.

Expected directory structure:

```text
data/
└── raw/
    └── trashnet/
        ├── cardboard/
        ├── glass/
        ├── metal/
        ├── paper/
        ├── plastic/
        └── trash/
```

### 2. Install Dependencies

```bash
python -m pip install pillow torch torchvision numpy matplotlib
```

### 3. Prepare the Dataset

Run the following commands from the project root directory:

```bash
python src/data/inspect_dataset.py
python src/data/prepare_dataset.py
python src/data/split_dataset.py
```

These scripts inspect the original images, preprocess them
to 224 x 224 RGB images, and generate reproducible dataset
splits.

### 4. Load the Dataset

```python
from src.data.dataset import WasteDataset
from torchvision import transforms

train_dataset = WasteDataset(
    split="train",
    transform=transforms.ToTensor()
)

val_dataset = WasteDataset(
    split="val",
    transform=transforms.ToTensor()
)

test_dataset = WasteDataset(
    split="test",
    transform=transforms.ToTensor()
)

print(len(train_dataset))
print(len(val_dataset))
print(len(test_dataset))
```

Expected output:

```text
1762
376
383
```

## Development
