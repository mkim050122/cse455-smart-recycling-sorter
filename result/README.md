## Main Findings

- **Lighting augmentation helped most on very-dark images:** average accuracy increased from **76.4% to 81.8%** across three training runs.
- **Background removal reduced accuracy for both models:** the baseline dropped from **89.73% to 66.67%**, and the lighting-augmented model dropped from **89.30% to 67.97%**.
- **Retraining on segmented images recovered some accuracy:** in a separate single-seed experiment, segmented-test accuracy increased from **71.54% to 81.98%**. Training and testing on original images still performed better at **91.38%**.
- **High confidence did not guarantee a correct prediction:** one glass image was classified as metal with **99.98% confidence** after background removal.

## Models and Evaluation

Both main models use an ImageNet-pretrained ResNet18 with a six-category output layer. The baseline uses random crops, horizontal flips, and rotations. The lighting-augmented model also uses random brightness and contrast changes during training.

Results below are mean accuracy ± sample standard deviation across the three runs. Error bars show variation between training runs, not confidence intervals.

### Lighting Comparison

![Accuracy across five brightness conditions](./figures/brightness.png)

*Lines show average accuracy across three training seeds. Small points show individual runs, and error bars show one sample standard deviation.*

| Lighting condition | Brightness factor | Baseline accuracy (%) | Lighting-augmented accuracy (%) | Difference (percentage points) |
|---|---:|---:|---:|---:|
| Very dark | 0.50× | 76.4 ± 2.2 | 81.8 ± 2.8 | +5.4 |
| Dark | 0.75× | 88.0 ± 1.4 | 88.9 ± 1.1 | +0.9 |
| Original | 1.00× | 89.7 ± 0.8 | 89.3 ± 0.5 | −0.4 |
| Bright | 1.25× | 86.9 ± 1.5 | 88.2 ± 0.6 | +1.2 |
| Very bright | 1.50× | 79.0 ± 2.8 | 82.2 ± 1.2 | +3.2 |

Lighting augmentation helped most under the largest brightness changes. On original images, accuracy decreased slightly from 89.7% to 89.3%. The gains also varied across runs, so the average improvement does not mean every training run benefited equally.

### Background-Removal Comparison

We used U2NetP through `rembg` to separate the foreground from the background and replaced removed regions with white pixels. Both models in this comparison were trained on original images.

![Accuracy before and after background removal](./figures/background-removal.png)

*Bars show average accuracy across three training seeds on original and segmented versions of the same 383 test images. Error bars show one sample standard deviation.*

| Test input | Baseline accuracy (%) | Lighting-augmented accuracy (%) | Difference (percentage points) |
|---|---:|---:|---:|
| Original images | 89.73 ± 0.80 | 89.30 ± 0.45 | −0.44 |
| Background removed | 66.67 ± 2.28 | 67.97 ± 0.40 | +1.31 |

*Differences are lighting-augmented minus baseline and were calculated before rounding.*

Background removal lowered baseline accuracy by 23.06 percentage points and lighting-augmented accuracy by 21.32 points. This experiment combines masking with white-background replacement, so it does not separate the effects of those two changes or measure performance at controlled levels of background clutter.

### Retraining on Segmented Images

In a separate experiment using **seed 42 only**, we trained one model on original images and another on segmented images. Both used geometric augmentation without lighting jitter and the same dataset split.

| Training images | Test images | Correct / 383 | Accuracy (%) | Macro-F1 |
|---|---|---:|---:|---:|
| Original | Original | 350 | 91.38 | 0.909 |
| Original | Segmented | 274 | 71.54 | 0.675 |
| Segmented | Original | 225 | 58.75 | 0.569 |
| Segmented | Segmented | 314 | 81.98 | 0.803 |

Training on segmented images improved segmented-test accuracy by 10.44 percentage points, correcting 59 predictions while introducing 19 new mistakes. The matched segmented pipeline still performed 9.40 points below the matched original pipeline.

## Conclusions and Next Steps

Lighting augmentation improved performance under large brightness changes, with little change on original images. Removing backgrounds at test time reduced accuracy for models trained on original photos. Training on segmented images recovered part of that loss, but the original-image pipeline remained stronger in the separate retraining experiment.

The test set contains only 383 images, and synthetic brightness changes do not reproduce all effects of real lighting. The retraining experiment also used only one seed.

Next steps include:

- Repeat segmentation retraining across several seeds.
- Evaluate new objects under real lighting and background clutter.
- Compare segmentation methods, mask quality, and background-fill choices.
- Test training on a mixture of original and segmented images.
- Evaluate and calibrate confidence scores using validation data.
- Extend the demonstration to accept new uploads and connect predictions to verified local disposal guidance.