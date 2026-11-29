"""Train a scratch CNN or fine-tune ConvNeXt/MambaVision; test data is not loaded here."""

import argparse
import csv
from importlib.metadata import version
import json
import os
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .model import CNN_MODELS, build_model
from .prepare_genimage import pixel_digest
from .prepare_genimage_train import FOLD_COUNT, audited_rows


ROOT = Path(__file__).resolve().parents[1]


def training_augmentation(crop_size: int) -> list:
    """Return the shared random crop and horizontal flip."""
    return [
        transforms.RandomCrop(crop_size, padding=4, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(p=0.5),
    ]


def make_transform(
    image_size: int = 32, mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5), augment: bool = False,
) -> transforms.Compose:
    """Resize and normalize RGB images, with augmentation when training."""
    resize = transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC)
    augmentation = training_augmentation(image_size) if augment else []
    return transforms.Compose([resize, *augmentation, transforms.ToTensor(), transforms.Normalize(mean, std)])


TRANSFORM = make_transform()


class CifakeDataset(Dataset):
    """Load a named split from the fixed CIFAKE manifest."""

    def __init__(self, split, augment=False, transform=None):
        if augment and split != "train":
            raise ValueError("Augmentation is allowed only for the training split.")
        base_transform = TRANSFORM if transform is None else transform
        self.transform = transforms.Compose([*training_augmentation(32), base_transform]) if augment else base_transform
        with (ROOT / "splits/cifake.csv").open(newline="") as handle:
            self.rows = [row for row in csv.DictReader(handle) if row["split"] == split]
        if not self.rows:
            raise ValueError(f"No images in split {split!r}; run prepare_data.py first.")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(ROOT / "data/cifake" / row["path"]) as image:
            if image.size != (32, 32) or image.mode != "RGB":
                raise ValueError(f"Expected 32x32 RGB image: {row['path']}")
            tensor = self.transform(image)
        return tensor, int(row["label"])


class GenImageTrainingDataset(Dataset):
    """Load and validate pixels for the selected GenImage training rows."""

    def __init__(self, rows, transform):
        if not rows:
            raise ValueError("No GenImage images in the selected split.")
        self.root = (ROOT / "data/genimage-train").resolve()
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (self.root / row["path"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Unsafe GenImage training path: {row['path']}")
        with Image.open(path) as source:
            image = source.convert("RGB")
            if pixel_digest(image) != row["digest"]:
                raise ValueError(f"GenImage training image changed after preparation: {row['path']}")
            return self.transform(image), int(row["label"])


def classification_metrics(confusion: Sequence[Sequence[int]]) -> dict:
    """Compute binary classification metrics with FAKE as the positive class."""
    tn, fp = confusion[0]
    fn, tp = confusion[1]
    count = tn + fp + fn + tp
    return {
        "accuracy": (tn + tp) / count if count else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "confusion_matrix": confusion,
        "images": count,
    }


def run_epoch(
    model: nn.Module, loader: DataLoader, device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None, amp: bool = False,
) -> dict:
    """Train for one epoch when an optimizer is supplied or evaluate otherwise."""
    model.train(optimizer is not None)
    total_loss = count = 0
    confusion = torch.zeros((2, 2), dtype=torch.long, device=device)
    criterion = nn.CrossEntropyLoss()
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss; training stopped.")
            if optimizer is not None:
                if scaler is None:
                    loss.backward()
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
            total_loss += loss.item() * labels.numel()
            count += labels.numel()
            predictions = logits.detach().argmax(dim=1)
            confusion += torch.bincount(labels * 2 + predictions, minlength=4).reshape(2, 2)
    if count == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    return dict(classification_metrics(confusion.cpu().tolist()), loss=total_loss / count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*CNN_MODELS, "convnextv2-tiny", "mambavision-t"), default="small-cnn")
    parser.add_argument("--dataset", choices=("cifake", "genimage"), default="cifake")
    parser.add_argument("--fold", choices=range(1, FOLD_COUNT + 1), type=int,
                        help="GenImage fold to hold out and score after checkpoint selection")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, help="default: 0.001 for small CNN, 0.0001 for pretrained models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--workers", type=int, default=0, help="data-loading worker processes")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", action="store_true", help="use CUDA mixed precision")
    parser.add_argument("--augment", dest="augmentation", action="store_true",
                        help="apply random crops and horizontal flips to training images only")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/cnn-baseline")
    args = parser.parse_args()
    pretrained = args.model not in CNN_MODELS
    if args.fold is not None and args.dataset != "genimage":
        parser.error("--fold requires --dataset genimage.")
    if args.dataset == "genimage" and args.model == "small-cnn":
        parser.error("GenImage training requires a 224x224 model. Use --model small-cnn-224 for the CNN.")
    if args.lr is None:
        args.lr = 1e-4 if pretrained else 1e-3
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.lr <= 0 or args.workers < 0:
        parser.error("epochs, batch size, threads, and learning rate must be positive; workers cannot be negative")
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}; choose a new run directory.")
    if args.dataset == "genimage":
        if not (ROOT / "data/genimage-train").is_dir():
            parser.error("GenImage training data are missing. Run prepare_genimage_train.py first.")
        rows, data_audit = audited_rows(ROOT / "splits/genimage_train.csv", ROOT / "splits/genimage_train_audit.json")
    else:
        data_audit = json.loads((ROOT / "splits/data_audit.json").read_text())

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use CUDA-enabled PyTorch and run where the GPU is accessible.")
    if args.model == "mambavision-t" and device.type != "cuda":
        parser.error("MambaVision requires CUDA; use the Mamba environment with --device cuda.")
    if args.amp and device.type != "cuda":
        parser.error("--amp requires a CUDA device.")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    model = build_model(args.model, pretrained=pretrained).to(device)
    image_size = 32 if args.model == "small-cnn" else 224
    if pretrained:
        mean, std = model.pretrained_cfg["mean"], model.pretrained_cfg["std"]
    elif image_size == 224:
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    else:
        mean = std = (0.5,) * 3
    transform = make_transform(image_size, mean, std)
    if args.dataset == "genimage":
        training_transform = make_transform(image_size, mean, std, augment=args.augmentation)
        train_data = GenImageTrainingDataset(
            [row for row in rows if row["split"] == "train" and int(row["fold"]) != args.fold], training_transform)
        val_data = GenImageTrainingDataset([row for row in rows if row["split"] == "val"], transform)
    else:
        train_data = CifakeDataset("train", augment=args.augmentation, transform=transform)
        val_data = CifakeDataset("val", transform=transform)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=generator,
                              num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_data, batch_size=args.batch_size, num_workers=args.workers,
                            pin_memory=device.type == "cuda")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    args.output.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "output": str(args.output), "device": str(device),
              "python": sys.version,
              "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
              "parameters": sum(p.numel() for p in model.parameters()),
              "labels": {"REAL": 0, "FAKE": 1},
              "training_transform": repr(train_data.transform),
              "augmentation_policy": {"crop_size": image_size if args.dataset == "genimage" else 32,
                                      "padding": 4, "padding_mode": "reflect",
                                      "horizontal_flip_probability": 0.5} if args.augmentation else None,
              "input_size": image_size, "pretrained": pretrained,
              "normalization_mean": list(mean), "normalization_std": list(std),
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "cuda": torch.version.cuda,
              "weight_decay": 1e-4,
              "data_audit": data_audit}
    if pretrained:
        import timm

        config.update(timm=str(timm.__version__), pretrained_cfg=model.pretrained_cfg)
    if args.model == "mambavision-t":
        config.update(transformers=version("transformers"), mamba_ssm=version("mamba-ssm"))
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Model: {args.model}; device: {device}; AMP: {args.amp}; parameters: {config['parameters']:,}; "
          f"training images: {len(train_data):,}; validation images: {len(val_data):,}", flush=True)
    best_f1 = -1.0
    with (args.output / "history.csv").open("w", newline="") as handle:
        fields = ("epoch", "train_loss", "train_accuracy", "train_f1", "val_loss", "val_accuracy", "val_f1", "seconds")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            train_metrics = run_epoch(model, train_loader, device, optimizer, scaler=scaler, amp=args.amp)
            val_metrics = run_epoch(model, val_loader, device, amp=args.amp)
            if device.type == "cuda":
                torch.cuda.synchronize()
            row = {"epoch": epoch, "seconds": time.perf_counter() - started,
                   **{f"train_{key}": train_metrics[key] for key in ("loss", "accuracy", "f1")},
                   **{f"val_{key}": val_metrics[key] for key in ("loss", "accuracy", "f1")}}
            writer.writerow(row)
            handle.flush()
            if val_metrics["f1"] > best_f1:
                best_f1 = val_metrics["f1"]
                temporary = args.output / "best.pt.tmp"
                torch.save({"model": model.state_dict(), "epoch": epoch, "validation": val_metrics,
                            "config": config}, temporary)
                temporary.replace(args.output / "best.pt")
            print(f"Epoch {epoch}/{args.epochs}: train loss={train_metrics['loss']:.4f}, "
                  f"val loss={val_metrics['loss']:.4f}, val accuracy={val_metrics['accuracy']:.3%}, "
                  f"val F1={val_metrics['f1']:.4f}, {row['seconds']:.1f}s", flush=True)
    print(f"Best validation F1: {best_f1:.4f}; checkpoint: {args.output / 'best.pt'}")
    if args.fold is not None:
        fold_data = GenImageTrainingDataset([row for row in rows if int(row["fold"]) == args.fold], transform)
        fold_loader = DataLoader(fold_data, batch_size=args.batch_size, num_workers=args.workers,
                                 pin_memory=device.type == "cuda")
        checkpoint = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        metrics = run_epoch(model, fold_loader, device, amp=args.amp)
        result = dict(metrics, dataset=args.dataset, model=args.model, fold=args.fold,
                      selected_epoch=checkpoint["epoch"], manifest_sha256=data_audit["manifest_sha256"])
        (args.output / "fold_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"GenImage fold {args.fold}: F1={metrics['f1']:.4f}; images: {metrics['images']:,}")


if __name__ == "__main__":
    main()
