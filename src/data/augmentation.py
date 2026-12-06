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


def build_baseline_transform(image_size, crop_scale_min):
    transform = _build_transform([
        transforms.RandomResizedCrop(image_size, scale=(crop_scale_min, 1.0)),
        transforms.RandomHorizontalFlip(),
    ])
    description = (
        f"RandomResizedCrop({image_size}, scale=({crop_scale_min}, 1.0)), "
        "RandomHorizontalFlip, ImageNet normalization"
    )
    return transform, description


def build_eval_transform(image_size):
    transform = _build_transform([transforms.Resize(image_size)])
    return transform, f"Resize({image_size}), ImageNet normalization"
