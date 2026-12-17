from dataclasses import dataclass
from pathlib import Path
import random
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .datasets import SegmentationDataset
from .io import writeJson


@dataclass
class SegmentationResult:
    class_labels: torch.Tensor      # (H, W) int64 semantic class IDs
    instance_labels: torch.Tensor   # (H, W) int64 instance IDs (0 = background, 1..K = instances)
    confidence: torch.Tensor        # (H, W) float32 per-pixel confidence in [0, 1]
    classes: list[str]
    instances: list[dict]


class TinyUNet(nn.Module):
    def __init__(self, classes=4):
        super().__init__()
        def block(a, b):
            return nn.Sequential(
                nn.Conv2d(a, b, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(b, b, 3, padding=1), nn.ReLU(inplace=True),
            )
        self.encoder = block(3, 16)
        self.middle = block(16, 32)
        self.decoder = block(48, 16)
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
    union = confusion.sum(axis=0) + confusion.sum(axis=1) - intersection
    iou = np.divide(intersection, union, out=np.zeros(len(union), float), where=union > 0)
    present = union > 0
    return {
        "pixel_accuracy": float(intersection.sum() / confusion.sum()) if confusion.sum() else None,
        "mean_iou": float(iou[present].mean()) if present.any() else None,
        "per_class_iou": [float(value) if exists else None for value, exists in zip(iou, present)],
        "confusion_matrix": confusion.tolist(),
    }


@torch.inference_mode()
def EvaluateLoader(model, loader, classes, device="cpu"):
    model.eval()
    confusion = np.zeros((classes, classes), np.int64)
    for images, targets in loader:
        predicted = model(images.to(device)).argmax(1).cpu()
        valid = targets != 255
        counts = torch.bincount(classes * targets[valid] + predicted[valid], minlength=classes * classes)
        confusion += counts.reshape(classes, classes).numpy()
    return SegmentationMetrics(confusion)


def Train(manifest, output, epochs=16, batch_size=8, learning_rate=0.002, seed=42, size=(96, 128), device="cpu"):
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
    history, best = [], -1.0
    settings = {
        "manifest": str(Path(manifest).resolve()),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "size": list(size),
        "device": device,
    }
    writeJson(output / "experiment.json", settings)
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, samples = 0.0, 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            if not (targets != 255).any():
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), targets, ignore_index=255)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(images)
            samples += len(images)
        if samples == 0:
            raise ValueError("Training split contains no labeled pixels")
        metrics = EvaluateLoader(model, val_loader, len(train_set.classes), device)
        score = metrics["mean_iou"]
        if score is None:
            raise ValueError("Validation split contains no labeled pixels")
        history.append({"epoch": epoch, "training_loss": total_loss / samples, "validation": metrics})
        print(f"Epoch {epoch}/{epochs}: loss={total_loss/samples:.4f}, validation mIoU={score:.4f}", flush=True)
        if score > best:
            best = score
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "classes": train_set.classes,
                    "size": list(size),
                    "epoch": epoch,
                    "seed": seed,
                    "validation_mean_iou": best,
                    "architecture": "TinyUNet-v1",
                },
                output / "best.pt",
            )
        writeJson(output / "history.json", history)
    return output / "best.pt"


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


def connectedInstancesFromSemantic(
    class_map: np.ndarray,
    conf_map: np.ndarray,
    classes: list[str],
    min_pixels: int = 32,
) -> tuple[np.ndarray, list[dict]]:
    """Split disconnected 2D semantic foreground regions into distinct instance IDs."""
    instance_map = np.zeros(class_map.shape, dtype=np.int64)
    instances: list[dict] = []
    next_id = 1
    unique_classes = np.unique(class_map)
    for cls_id in unique_classes:
        cls_id = int(cls_id)
        if cls_id == 0:
            continue
        binary = (class_map == cls_id).astype(np.uint8)
        num_labels, comp_map, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for comp_idx in range(1, num_labels):
            area = int(stats[comp_idx, cv2.CC_STAT_AREA])
            if area < min_pixels:
                continue
            region = comp_map == comp_idx
            instance_map[region] = next_id
            x = int(stats[comp_idx, cv2.CC_STAT_LEFT])
            y = int(stats[comp_idx, cv2.CC_STAT_TOP])
            w = int(stats[comp_idx, cv2.CC_STAT_WIDTH])
            h = int(stats[comp_idx, cv2.CC_STAT_HEIGHT])
            score = float(conf_map[region].mean()) if conf_map is not None else 1.0
            cls_name = classes[cls_id] if cls_id < len(classes) else f"class_{cls_id}"
            instances.append(
                {
                    "instance_id": next_id,
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "score": score,
                    "bbox_xyxy": [x, y, x + w, y + h],
                    "pixel_area": area,
                }
            )
            next_id += 1
    return instance_map, instances


@torch.inference_mode()
def inferInstance(
    rgb: np.ndarray,
    mode: str = "none",
    checkpoint=None,
    device: str = "cpu",
    score_threshold: float = 0.5,
    mask_threshold: float = 0.5,
    min_instance_pixels: int = 32,
) -> SegmentationResult:
    """Run semantic or instance segmentation and return aligned class, instance, and confidence maps."""
    h, w = rgb.shape[:2]
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float() / 255.0

    if mode == "none":
        zeros = torch.zeros((h, w), dtype=torch.int64)
        ones = torch.ones((h, w), dtype=torch.float32)
        return SegmentationResult(zeros, zeros.clone(), ones, ["unlabeled"], [])

    if mode == "instance_pretrained":
        from torchvision.models.detection import (
            maskrcnn_resnet50_fpn_v2,
            MaskRCNN_ResNet50_FPN_V2_Weights,
        )

        weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        model = maskrcnn_resnet50_fpn_v2(weights=weights).to(device).eval()
        categories = list(weights.meta["categories"])
        prediction = model([tensor.to(device)])[0]

        scores = prediction["scores"].detach().cpu().numpy()
        labels = prediction["labels"].detach().cpu().numpy()
        boxes = prediction["boxes"].detach().cpu().numpy()
        masks = prediction["masks"].detach().cpu().numpy()  # (N, 1, H, W)

        class_map = np.zeros((h, w), dtype=np.int64)
        instance_map = np.zeros((h, w), dtype=np.int64)
        conf_map = np.zeros((h, w), dtype=np.float32)
        instances: list[dict] = []

        # Paint from lowest to highest score so higher-confidence instances win overlaps.
        order = np.argsort(scores)
        next_id = 1
        for idx in order:
            score = float(scores[idx])
            if score < score_threshold:
                continue
            prob_mask = masks[idx, 0]
            binary = prob_mask >= mask_threshold
            area = int(binary.sum())
            if area < min_instance_pixels:
                continue
            cls_id = int(labels[idx])
            class_map[binary] = cls_id
            instance_map[binary] = next_id
            conf_map[binary] = np.maximum(conf_map[binary], prob_mask[binary].astype(np.float32) * score)
            cls_name = categories[cls_id] if cls_id < len(categories) else f"class_{cls_id}"
            instances.append(
                {
                    "instance_id": next_id,
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "score": score,
                    "bbox_xyxy": [float(v) for v in boxes[idx]],
                    "pixel_area": area,
                }
            )
            next_id += 1

        return SegmentationResult(
            torch.from_numpy(class_map).contiguous(),
            torch.from_numpy(instance_map).contiguous(),
            torch.from_numpy(conf_map).contiguous(),
            categories,
            instances,
        )

    if mode == "tiny":
        if not checkpoint:
            raise ValueError("TinyUNet inference requires --checkpoint or a config checkpoint")
        model, saved = LoadModel(checkpoint, device)
        images = F.interpolate(tensor.unsqueeze(0), size=saved["size"], mode="bilinear", align_corners=False)
        logits = model(images.to(device))
        classes = list(saved["classes"])
    elif mode == "pretrained":
        from torchvision.models.segmentation import (
            deeplabv3_mobilenet_v3_large,
            DeepLabV3_MobileNet_V3_Large_Weights,
        )

        weights = DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
        model = deeplabv3_mobilenet_v3_large(weights=weights).to(device).eval()
        logits = model(weights.transforms()(tensor).unsqueeze(0).to(device))["out"]
        classes = list(weights.meta["categories"])
    else:
        raise ValueError(f"Unknown segmentation mode: {mode}")

    logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
    probs = F.softmax(logits, dim=1)
    max_probs, class_labels = probs.max(dim=1)
    # Explicit CPU transfer; downstream CPU-to-C++ view is zero-copy.
    class_labels = class_labels.squeeze(0).to("cpu").to(torch.int64).contiguous()
    confidence = max_probs.squeeze(0).to("cpu").to(torch.float32).contiguous()

    instance_np, instances = connectedInstancesFromSemantic(
        class_labels.numpy(),
        confidence.numpy(),
        classes,
        min_pixels=min_instance_pixels,
    )
    return SegmentationResult(
        class_labels=class_labels,
        instance_labels=torch.from_numpy(instance_np).contiguous(),
        confidence=confidence,
        classes=classes,
        instances=instances,
    )


@torch.inference_mode()
def Infer(rgb, mode="none", checkpoint=None, device="cpu"):
    """Backwards-compatible semantic inference returning (class_labels, classes)."""
    result = inferInstance(rgb, mode=mode, checkpoint=checkpoint, device=device)
    return result.class_labels, result.classes
