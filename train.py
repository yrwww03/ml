"""EuroSAT loading, the ResNet-18 training strategies, and one training run."""

import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.datasets import EuroSAT
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms.functional import pil_to_tensor

from experiment import STRATEGIES, batch_stream, lr_factor, make_splits

IMAGE_COUNT = 27_000
CLASS_COUNT = 10
EVAL_BATCH = 250
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_eurosat(data_dir):
    """Return images as one uint8 tensor [N, 3, 64, 64], labels, and class names.

    The first call downloads EuroSAT and saves the decoded images. Keeping them
    all in memory avoids slow data-loading worker processes on Windows.
    """
    data_dir = Path(data_dir)
    cache = data_dir / "eurosat_uint8.pt"
    if not cache.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        dataset = EuroSAT(root=str(data_dir), download=True)
        if len(dataset) != IMAGE_COUNT or len(dataset.classes) != CLASS_COUNT:
            raise SystemExit(
                f"Expected {IMAGE_COUNT} images in {CLASS_COUNT} classes, but found "
                f"{len(dataset)} in {len(dataset.classes)}. The download is probably "
                f"incomplete: delete {data_dir / 'eurosat'} and run this again."
            )
        print("Decoding EuroSAT images (first run only)...", flush=True)
        images = torch.stack([pil_to_tensor(dataset[i][0]) for i in range(len(dataset))])
        temporary = cache.with_suffix(".tmp")
        torch.save(
            {"images": images, "labels": list(dataset.targets), "classes": list(dataset.classes)},
            temporary,
        )
        os.replace(temporary, cache)
    saved = torch.load(cache, weights_only=True)
    return saved["images"], saved["labels"], saved["classes"]


def build_model(strategy):
    spec = STRATEGIES[strategy]
    weights = ResNet18_Weights.IMAGENET1K_V1 if spec["pretrained"] else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, CLASS_COUNT)
    if spec["trainable"] is not None:
        for name, block in model.named_children():
            block.requires_grad_(name in spec["trainable"])
    return model


def set_train_mode(model, strategy):
    """Use training mode, but keep frozen blocks in evaluation mode.

    Otherwise their batch-norm statistics would adapt to EuroSAT, and the
    "frozen" features would not really be frozen.
    """
    model.train()
    trainable = STRATEGIES[strategy]["trainable"]
    if trainable is not None:
        for name, block in model.named_children():
            if name not in trainable:
                block.eval()


def prepare_images(images, image_size, device, augment):
    """Move uint8 images to the device, flip them if asked, resize, and normalize."""
    x = images.to(device).float() / 255
    if augment:  # satellite images have no natural "up", so flip both ways
        for dimension in (-1, -2):
            flip = torch.rand(len(x), 1, 1, 1, device=device) < 0.5
            x = torch.where(flip, x.flip(dimension), x)
    x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.inference_mode()
def predict(model, images, indices, cfg, device):
    model.eval()
    predictions = []
    for start in range(0, len(indices), EVAL_BATCH):
        batch = torch.tensor(indices[start : start + EVAL_BATCH])
        x = prepare_images(images[batch], cfg.image_size, device, augment=False)
        with torch.autocast(device.type, enabled=cfg.amp):
            logits = model(x)
        predictions += logits.argmax(dim=1).tolist()
    return predictions


def train_model(cfg, dataset, device):
    """Train one model and return its results as a JSON-ready dictionary."""
    images, labels, classes = dataset
    train_indices, val_indices, test_indices = make_splits(labels, cfg.n_per_class, cfg.seed)
    label_tensor = torch.tensor(labels)
    batches = batch_stream(train_indices, cfg.batch_size, cfg.seed)

    torch.manual_seed(cfg.seed)
    model = build_model(cfg.strategy).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        parameters, lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay
    )
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.amp)

    step = 0
    train_seconds = 0.0
    history = []
    diverged = False
    while step < cfg.steps and not diverged:
        set_train_mode(model, cfg.strategy)
        chunk = min(cfg.eval_every, cfg.steps - step)
        loss_sum = torch.zeros((), device=device)
        started = time.perf_counter()
        for _ in range(chunk):
            for group in optimizer.param_groups:
                group["lr"] = cfg.lr * lr_factor(step, cfg.steps)
            batch = torch.tensor(next(batches))
            x = prepare_images(images[batch], cfg.image_size, device, augment=True)
            y = label_tensor[batch].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=cfg.amp):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach()
            step += 1
        train_loss = loss_sum.item() / chunk  # .item() waits for the GPU to finish
        train_seconds += time.perf_counter() - started

        diverged = not math.isfinite(train_loss)
        predictions = predict(model, images, val_indices, cfg, device)
        correct = sum(p == labels[i] for p, i in zip(predictions, val_indices))
        history.append(
            {
                "step": step,
                "train_loss": None if diverged else train_loss,
                "val_acc": correct / len(val_indices),
            }
        )

    result = {
        "config": asdict(cfg),
        "val_acc": history[-1]["val_acc"],
        "train_seconds": train_seconds,
        "diverged": diverged,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "history": history,
        "torch_version": str(torch.__version__),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    if cfg.stage == "main":  # the learning-rate search never sees the test set
        confusion = [[0] * CLASS_COUNT for _ in range(CLASS_COUNT)]
        for p, i in zip(predict(model, images, test_indices, cfg, device), test_indices):
            confusion[labels[i]][p] += 1
        result["classes"] = classes
        result["confusion"] = confusion  # rows: true class, columns: predicted class
        result["test_acc"] = sum(confusion[c][c] for c in range(CLASS_COUNT)) / len(test_indices)
    return result
