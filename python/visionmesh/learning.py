import json
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .datasets import SegmentationDataset
from .io import writeJson


class TinyUNet(nn.Module):
    def __init__(self, classes=4):
        super().__init__()
        def Block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(b, b, 3, padding=1), nn.ReLU(inplace=True))
        self.encoder = Block(3, 16)
        self.middle = Block(16, 32)
        self.decoder = Block(48, 16)
        self.head = nn.Conv2d(16, classes, 1)

    def forward(self, x):
        skip = self.encoder(x)
        low = self.middle(F.max_pool2d(skip, 2))
        up = F.interpolate(low, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.decoder(torch.cat([skip, up], dim=1)))


def SeedEverything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    torch.use_deterministic_algorithms(True)


def SegmentationMetrics(confusion):
    confusion = np.asarray(confusion, dtype=np.int64)
    intersection = np.diag(confusion)
    union = confusion.sum(axis=0)+confusion.sum(axis=1)-intersection
    iou = np.divide(intersection, union, out=np.zeros(len(union), float), where=union > 0)
    present = union > 0
    return {"pixel_accuracy": float(intersection.sum()/confusion.sum()) if confusion.sum() else None,
            "mean_iou": float(iou[present].mean()) if present.any() else None,
            "per_class_iou": [float(value) if exists else None for value, exists in zip(iou, present)],
            "confusion_matrix": confusion.tolist()}


@torch.inference_mode()
def EvaluateLoader(model, loader, classes, device="cpu"):
    model.eval()
    confusion = np.zeros((classes, classes), np.int64)
    for images, targets in loader:
        predicted = model(images.to(device)).argmax(1).cpu()
        valid = targets != 255
        counts = torch.bincount(classes*targets[valid]+predicted[valid], minlength=classes*classes)
        confusion += counts.reshape(classes, classes).numpy()
    return SegmentationMetrics(confusion)


def Train(manifest, output, epochs=16, batch_size=8, learning_rate=.002, seed=42, size=(96, 128), device="cpu"):
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch size, and learning rate must be positive")
    SeedEverything(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train_set = SegmentationDataset(manifest, "train", size)
    val_set = SegmentationDataset(manifest, "val", size)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_set, batch_size=batch_size, num_workers=0)
    model = TinyUNet(len(train_set.classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history, best = [], -1.
    settings = {"manifest": str(Path(manifest).resolve()), "epochs": epochs, "batch_size": batch_size,
                "learning_rate": learning_rate, "seed": seed, "size": list(size), "device": device}
    writeJson(output/"experiment.json", settings)
    for epoch in range(1, epochs+1):
        model.train()
        total_loss, samples = 0., 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            if not (targets != 255).any():
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), targets, ignore_index=255)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())*len(images)
            samples += len(images)
        if samples == 0:
            raise ValueError("Training split contains no labeled pixels")
        metrics = EvaluateLoader(model, val_loader, len(train_set.classes), device)
        score = metrics["mean_iou"]
        if score is None:
            raise ValueError("Validation split contains no labeled pixels")
        history.append({"epoch": epoch, "training_loss": total_loss/samples, "validation": metrics})
        print(f"Epoch {epoch}/{epochs}: loss={total_loss/samples:.4f}, validation mIoU={score:.4f}", flush=True)
        if score > best:
            best = score
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "classes": train_set.classes, "size": list(size), "epoch": epoch, "seed": seed,
                        "validation_mean_iou": best, "architecture": "TinyUNet-v1"}, output/"best.pt")
        writeJson(output/"history.json", history)
    return output/"best.pt"


def LoadModel(checkpoint, device="cpu"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("architecture") != "TinyUNet-v1":
        raise ValueError("Unsupported checkpoint architecture")
    model = TinyUNet(len(saved["classes"]))
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), saved


def Evaluate(manifest, checkpoint, split="test", device="cpu"):
    model, saved = LoadModel(checkpoint, device)
    dataset = SegmentationDataset(manifest, split, saved["size"])
    if dataset.classes != saved["classes"]:
        raise ValueError("Checkpoint and manifest class order differ")
    metrics = EvaluateLoader(model, DataLoader(dataset, batch_size=8), len(saved["classes"]), device)
    return {"split": split, "images": len(dataset), "classes": saved["classes"], **metrics}


@torch.inference_mode()
def Infer(rgb, mode="none", checkpoint=None, device="cpu"):
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()/255.
    if mode == "none":
        return torch.zeros(rgb.shape[:2], dtype=torch.int64), ["unlabeled"]
    if mode == "tiny":
        if not checkpoint:
            raise ValueError("TinyUNet inference requires --checkpoint or a config checkpoint")
        model, saved = LoadModel(checkpoint, device)
        images = F.interpolate(tensor.unsqueeze(0), size=saved["size"], mode="bilinear", align_corners=False)
        logits = model(images.to(device))
        classes = saved["classes"]
    elif mode == "pretrained":
        from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large, DeepLabV3_MobileNet_V3_Large_Weights
        weights = DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
        model = deeplabv3_mobilenet_v3_large(weights=weights).to(device).eval()
        logits = model(weights.transforms()(tensor).unsqueeze(0).to(device))["out"]
        classes = weights.meta["categories"]
    else:
        raise ValueError(f"Unknown segmentation mode: {mode}")
    logits = F.interpolate(logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
    # This device transfer is explicit. The downstream CPU-to-C++ view is zero-copy.
    labels = logits.argmax(1).squeeze(0).to("cpu").contiguous()
    return labels, list(classes)
