"""Build image transforms for training and evaluation."""

from torchvision import transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _build_transform(image_transforms):
    return transforms.Compose([
        *image_transforms,
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_baseline_transform(image_size, crop_scale_min, *, lighting_augmentation=False):
    rotation_degrees = 15
    image_transforms = [
        transforms.RandomResizedCrop(image_size, scale=(crop_scale_min, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(
            rotation_degrees, interpolation=transforms.InterpolationMode.BILINEAR, fill=255,
        ),
    ]
    description = [
        f"RandomResizedCrop({image_size}, scale=({crop_scale_min}, 1.0))",
        "RandomHorizontalFlip",
        f"RandomRotation(degrees={rotation_degrees}, interpolation=bilinear, fill=255)",
    ]
    if lighting_augmentation:
        brightness = 0.2
        contrast = 0.2
        image_transforms.append(transforms.ColorJitter(brightness=brightness, contrast=contrast))
        description.append(f"ColorJitter(brightness={brightness}, contrast={contrast})")

    description.append("ImageNet normalization")
    return _build_transform(image_transforms), ", ".join(description)


def build_eval_transform(image_size):
    transform = _build_transform([transforms.Resize(image_size)])
    return transform, f"Resize({image_size}), ImageNet normalization"
