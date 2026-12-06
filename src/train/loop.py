"""Train and validate a classifier with separate backbone and head learning rates."""

import math
import time

import torch

from src.helpers.common import macro_f1


def build_scheduler(optimizer, steps_per_epoch, warmup_epochs, total_epochs):
    # Linear warmup, then cosine decay to zero, updated every step
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        if total_steps <= warmup_steps:
            return 1.0
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        preds = outputs.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        for t, p in zip(labels.cpu(), preds.cpu()):
            confusion[t, p] += 1

    return total_loss / total, correct / total, macro_f1(confusion)


def train_model(model, train_loader, val_loader, criterion, *, head_parameters,
                num_classes, args, device, output):
    head_parameters = list(head_parameters)
    head_ids = {id(parameter) for parameter in head_parameters}
    backbone_parameters = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": args.backbone_lr},
            {"params": head_parameters, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = build_scheduler(optimizer, len(train_loader), args.warmup_epochs, args.epochs)

    best_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        frozen = epoch <= args.freeze_epochs
        for parameter in backbone_parameters:
            parameter.requires_grad_(not frozen)

        start = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device, num_classes)
        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_f1,
            "backbone_lr": optimizer.param_groups[0]["lr"],
            "head_lr": optimizer.param_groups[1]["lr"],
            "backbone_frozen": frozen,
            "seconds": time.time() - start,
        }
        output.record_epoch(metrics)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            output.save_checkpoint(model, metrics)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                return best_epoch, best_f1, True

    return best_epoch, best_f1, False
