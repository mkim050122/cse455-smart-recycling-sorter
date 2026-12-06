"""Shared metrics and runtime helpers."""

import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def macro_f1(confusion):
    # confusion[true, pred]
    tp = confusion.diag().float()
    fp = confusion.sum(dim=0).float() - tp
    fn = confusion.sum(dim=1).float() - tp
    denom = 2 * tp + fp + fn
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp(min=1), torch.zeros_like(tp))
    return f1.mean().item()


def confusion_matrix(labels, preds, num_classes):
    # matrix[true, pred]
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(labels, preds):
        matrix[t, p] += 1
    return matrix


def per_class_metrics(matrix, class_names):
    tp = np.diag(matrix).astype(float)
    predicted = matrix.sum(axis=0).astype(float)
    support = matrix.sum(axis=1).astype(float)

    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)

    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(class_names)
    }
    macro_f1 = float(f1.mean())
    weighted_f1 = float((f1 * support).sum() / support.sum())
    return per_class, macro_f1, weighted_f1


def top_k_accuracy(probs, labels, k):
    top_k = np.argsort(-probs, axis=1)[:, :k]
    return float((top_k == labels[:, None]).any(axis=1).mean())


def expected_calibration_error(confidences, correct, num_bins):
    # Equal-width confidence bins over [0, 1]; ECE = sum over bins of
    # (bin size / total) * |bin accuracy - bin mean confidence|
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    total = len(confidences)
    ece = 0.0
    bins = []

    for i in range(num_bins):
        low, high = edges[i], edges[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(in_bin.sum())

        if count > 0:
            accuracy = float(correct[in_bin].mean())
            confidence = float(confidences[in_bin].mean())
            ece += (count / total) * abs(accuracy - confidence)
        else:
            accuracy, confidence = None, None

        bins.append({
            "lower": float(low),
            "upper": float(high),
            "count": count,
            "accuracy": accuracy,
            "mean_confidence": confidence,
        })

    return float(ece), bins
