
# Smart Recycling Sorter

**CSE 455 Final Project — Autumn 2026**

**Group 5**

## Team

- Junwoo Baek
- Nitya Kakulamarri
- Minseo Kim
- Jong-Hyun Lee

## Project Overview

Smart Recycling Sorter is a computer vision project that classifies waste materials under challenging visual conditions.

We investigate how lighting variation and background removal affect waste classification accuracy and whether targeted data augmentation can improve model robustness.

Our project uses an ImageNet-pretrained ResNet18 classifier trained on the TrashNet dataset. We compare geometric augmentation with geometric and lighting augmentation, evaluate both approaches across multiple random seeds, and examine the effects of background segmentation and retraining.

## Project Goals

- Classify waste into six material categories.
- Provide classification confidence scores.
- Compare baseline and augmented models.
- Evaluate robustness under different lighting conditions.
- Investigate how background removal affects classification.
- Evaluate whether retraining on segmented images improves performance.
- Map predictions to predefined disposal categories as part of the demonstration workflow.

## Project Structure

```text
app/           Demonstration application
data/          Dataset information, splits, and segmented images
experiments/   Model training configurations and experiment logs
result/        Evaluation results, metrics, and figures
src/           Data processing, model training, and evaluation code
```

For more detailed information:

- [Source Code and Training Instructions](src/README.md)
- [Training Experiments](experiments/README.md)
- [Evaluation Results and Analysis](result/README.md)
- [Background Segmentation Experiment](result/segmentation/README.md)

## Dataset Preparation

### Dataset

**Dataset Source:** [TrashNet](https://github.com/garythung/trashnet)

**Authors:** Gary Thung and Mindy Yang

**Download:** [dataset-resized.zip](https://github.com/garythung/trashnet/blob/master/data/dataset-resized.zip)

The original TrashNet dataset contains 2,527 images across six waste categories:

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

We use the resized version (512 x 384) and preprocess the images to 224 x 224 for model training.

After removing six images involved in duplicate pairs with conflicting labels, the final dataset contains **2,521 images**.

### Preprocessing

All images are:

- Converted to RGB.
- Resized to 224 x 224 pixels.
- Padded with white pixels to preserve the original aspect ratio.
- Saved in `data/processed/trashnet/`.

The preprocessing pipeline uses bilinear interpolation and is implemented in `src/data/prepare_dataset.py`.

### Dataset Splits

We use a fixed random seed (42) for reproducibility.

The dataset is split by class using approximately 70% training, 15% validation, and 15% testing.

| Split | Images |
|---|---:|
| Training | 1,762 |
| Validation | 376 |
| Test | 383 |
| **Total** | **2,521** |

The dataset split information is stored in:

`data/splits/trashnet_splits.csv`

### Dataset Loader

The PyTorch dataset loader is implemented in `src/data/dataset.py`.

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

## Model Architecture

We use **ResNet18** with pretrained ImageNet weights (`IMAGENET1K_V1`) for six-class waste classification.

The original final classification layer is replaced with:

- Dropout (0.2)
- Linear layer (512 to 6 output classes)

The model is implemented in `src/model/classifier.py`.

### Training Configuration

| Parameter | Setting |
|---|---|
| Architecture | ResNet18 |
| Pretrained weights | ImageNet (`IMAGENET1K_V1`) |
| Input size | 224 x 224 |
| Batch size | 32 |
| Maximum epochs | 25 |
| Backbone learning rate | 0.0001 |
| Classifier learning rate | 0.001 |
| Weight decay | 0.0001 |
| Optimizer | AdamW |
| Learning rate schedule | Warmup followed by cosine decay |
| Backbone freezing | First epoch |
| Dropout | 0.2 |
| Loss function | Class-weighted cross entropy |
| Early stopping | Validation macro-F1, patience 6 |

The training pipeline uses class weighting to address class imbalance.

## Data Augmentation

We compare two main augmentation configurations.

### 1. Geometric Augmentation

- RandomResizedCrop (scale 0.7 to 1.0)
- RandomHorizontalFlip
- RandomRotation (up to 15 degrees)
- ImageNet normalization

### 2. Geometric + Lighting Augmentation

This configuration uses the same geometric transformations with additional lighting augmentation:

- Random brightness adjustment (0.2)
- Random contrast adjustment (0.2)

The augmentation pipeline is implemented in:

`src/data/augmentation.py`

The main training scripts are located in `src/train/`.

## Background Segmentation

We investigate whether removing image backgrounds improves waste classification robustness.

Background removal is performed using the pretrained **U2NetP** model through the `rembg` library.

The segmentation pipeline:

1. Loads the original TrashNet images.
2. Uses U2NetP to identify and separate the foreground.
3. Removes the original background.
4. Replaces removed regions with white.
5. Saves the segmented images while preserving class labels and dataset splits.

The implementation is located in:

`src/data/background_segmentation.py`

### Segmentation Outputs

- `data/segmented/trashnet/` — Segmented images
- `data/splits/trashnet_segmented_splits.csv` — All segmented dataset splits
- `data/splits/trashnet_segmented_test.csv` — Test-only segmented manifest generated by the script

The segmentation pipeline processes all 2,521 images from the final dataset.

The segmented images and all-splits manifest are included in the repository.

## Evaluation

We evaluate model performance under different lighting and background conditions.

### Lighting Robustness

We generate modified test images using five brightness factors:

| Condition | Brightness Factor |
|---|---:|
| Very Dark | 0.50 |
| Dark | 0.75 |
| Original | 1.00 |
| Bright | 1.25 |
| Very Bright | 1.50 |

The lighting test generation script is:

`src/data/generate_lighting_test_sets.py`

Each lighting condition uses the same 383 held-out test images.

### Multi-Seed Evaluation

We evaluate both augmentation configurations using three random seeds.

The evaluation script is:

`src/evaluation/run_seed_experiments.py`

The aggregated results are stored in:

`result/seeds/summary.csv`

### Multi-Seed Accuracy Results

The following results are mean classification accuracies across three seeds.

| Test Condition | Geometric | Geometric + Lighting |
|---|---:|---:|
| Original | 89.73% | 89.30% |
| Very Dark | 76.41% | 81.81% |
| Dark | 87.99% | 88.86% |
| Bright | 86.95% | 88.16% |
| Very Bright | 79.03% | 82.25% |
| Segmented | 66.67% | 67.97% |
| Segmented (No Erased) | 67.64% | 68.89% |

The original and segmented evaluations use 383 test images. The segmented-no-erased evaluation excludes eight images where segmentation erased the relevant foreground, leaving 375 images.

### Key Findings

- Lighting augmentation improves robustness under substantial brightness changes.
- Very-dark accuracy increases from 76.41% to 81.81%.
- Very-bright accuracy increases from 79.03% to 82.25%.
- Performance on original images remains similar between the two augmentation configurations.
- Removing backgrounds from test images substantially reduces accuracy for models trained on original images.

These findings suggest that lighting augmentation can improve robustness to illumination changes, while background removal introduces a distribution shift that the original-image-trained models do not handle well.

For detailed accuracy comparisons, standard deviations, figures, and analysis, see the [Evaluation Results](result/README.md).

## Segmentation Retraining Experiment

We also conduct a separate experiment to investigate whether training directly on segmented images improves performance on segmented test images.

Two models are trained using:

- Original training images
- Background-segmented training images

Both models use the same dataset split and geometric augmentation without lighting augmentation.

This experiment uses **seed 42 only**, so its results should not be interpreted as three-seed averages.

### Results

| Training Images | Test Images | Accuracy |
|---|---|---:|
| Original | Original | 91.38% |
| Original | Segmented | 71.54% |
| Segmented | Original | 58.75% |
| Segmented | Segmented | 81.98% |

### Findings

Training on segmented images improves segmented-test accuracy from 71.54% to 81.98%, an increase of approximately 10.44 percentage points.

However, the model trained on segmented images performs substantially worse when evaluated on original images.

The original-image training and testing configuration achieves the highest accuracy in this experiment at 91.38%.

These results show that matching training and testing image conditions is important for model performance. Background segmentation alone does not guarantee better classification accuracy.

Full results are available in:

- [Segmentation Experiment Details](result/segmentation/README.md)
- [Segmentation Comparison CSV](result/segmentation/comparison.csv)

## Results and Visualizations

The repository includes:

- Classification metrics
- Confusion matrices
- Per-image predictions
- Multi-seed evaluation results
- Lighting robustness comparisons
- Background removal comparisons
- Segmentation retraining results
- Figures used in the final report

### Lighting Robustness Comparison

![Lighting robustness accuracy comparison](result/figures/brightness.png)

### Background Removal Comparison

![Background removal accuracy comparison](result/figures/background-removal.png)

Additional report figures are available in:

`result/figures/`

For detailed experimental analysis, see [result/README.md](result/README.md).

## Dataset Setup

The original TrashNet image files are not included in this GitHub repository. However, the generated background-segmented images and their all-splits manifest are included.

### 1. Download TrashNet

Download `dataset-resized.zip` from:

https://github.com/garythung/trashnet

Extract the ZIP file and copy the six category folders into:

`data/raw/trashnet/`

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

Install the core dependencies:

```bash
python -m pip install pillow torch torchvision numpy matplotlib
```

Background segmentation additionally requires `rembg` and a compatible ONNX Runtime installation.

The exact environment and package versions should be checked before reproducing the segmentation experiments.

### 3. Prepare the Dataset

Run the following commands from the project root directory:

```bash
python src/data/inspect_dataset.py
python src/data/prepare_dataset.py
python src/data/split_dataset.py
```

These scripts inspect the original images, preprocess them to 224 x 224 RGB images, and generate reproducible dataset splits.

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

## Training and Reproduction

Run the following commands from the project root directory after preparing the dataset.

### Geometric Augmentation

```bash
python src/train/train_baseline.py --no-lighting-augmentation --output-dir experiments/geometric
```

### Geometric + Lighting Augmentation

```bash
python src/train/train_baseline.py --lighting-augmentation --output-dir experiments/geometric-lighting
```

### No-Augmentation Experiment

```bash
python src/train/train_no_augmentation.py
```

### Generate Lighting Test Sets

```bash
python src/data/generate_lighting_test_sets.py
```

### Evaluate a Trained Model

For example:

```bash
python src/evaluation/evaluate_baseline.py --checkpoint experiments/geometric/best.pt --output-dir result/geometric
```

Training checkpoints must be available locally before running evaluation. Some model checkpoint files may not be tracked in Git.

Detailed training instructions and experiment configurations are documented in:

- [Source Code Instructions](src/README.md)
- [Training Experiments](experiments/README.md)
- [Segmentation Retraining Instructions](result/segmentation/README.md)

## Conclusions

Our experiments show that lighting augmentation improves waste classification performance under substantial brightness variations while maintaining similar accuracy on original test images.

Background removal introduces a larger distribution shift. Models trained on original images experience substantial accuracy reductions when evaluated on segmented images.

Retraining directly on segmented images recovers some performance on segmented inputs but reduces generalization to original images.

Overall, our findings highlight the importance of training-data diversity and matching training conditions with expected deployment environments.

## Limitations and Future Work

- Evaluate models using real-world lighting conditions rather than only synthetic brightness changes.
- Test more complex and diverse background environments.
- Repeat segmentation retraining across multiple random seeds.
- Compare different background segmentation methods.
- Investigate mixed training with original and segmented images.
- Evaluate confidence calibration and reliability.
- Extend the demonstration to real-world waste classification and disposal guidance.

## References

1. [TrashNet Dataset — Gary Thung and Mindy Yang](https://github.com/garythung/trashnet)
2. [ResNet: Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
3. [U²-Net: Going Deeper with Nested U-Structure for Salient Object Detection](https://arxiv.org/abs/2005.09007)
4. [rembg — Background Removal Library](https://github.com/danielgatis/rembg)
5. [ImageNet: A Large-Scale Hierarchical Image Database](https://www.image-net.org/)
