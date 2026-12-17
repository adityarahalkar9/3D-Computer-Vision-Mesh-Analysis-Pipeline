"""A manifest decouples experiments from any particular image collection."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from .io import readRgb, writeImage, writeJson


class SegmentationDataset(Dataset):
    def __init__(self, manifest, split, size=(96, 128)):
        self.path = Path(manifest).resolve()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.classes = data["classes"]
        if not 2 <= len(self.classes) <= 255:
            raise ValueError("Use 2-255 classes; reserve mask value 255 for ignored pixels")
        self.samples = [s for s in data["samples"] if s["split"] == split]
        self.size = tuple(size)
        if len(self.size) != 2 or min(self.size) < 16 or not self.samples:
            raise ValueError(f"Invalid image size or empty '{split}' split")
        image_splits = {}
        for sample in data["samples"]:
            key = str((self.path.parent/sample["image"]).resolve())
            if key in image_splits and image_splits[key] != sample["split"]:
                raise ValueError("The same image appears in multiple splits")
            image_splits[key] = sample["split"]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        record = self.samples[index]
        rgb = readRgb(self.path.parent/record["image"])
        mask = cv2.imdecode(np.fromfile(self.path.parent/record["mask"], np.uint8), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.ndim != 2 or mask.shape != rgb.shape[:2]:
            raise ValueError("Masks must be single-channel class IDs matching their image dimensions")
        if np.any((mask >= len(self.classes)) & (mask != 255)):
            raise ValueError("Mask class ID outside manifest classes (255 is ignored)")
        h, w = self.size
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()/255., torch.from_numpy(mask.astype(np.int64))


def Shapes(seed, height=96, width=128):
    rng = np.random.default_rng(seed)
    mask = np.zeros((height, width), np.uint8)
    x, y = int(rng.integers(width//12, width//3)), int(rng.integers(height//10, height//3))
    cv2.rectangle(mask, (x, y), (x+width//4, y+height//3), 1, -1)
    x, y = int(rng.integers(width//2, width*4//5)), int(rng.integers(height//4, height*3//4))
    cv2.circle(mask, (x, y), min(height, width)//6, 2, -1)
    x, y = int(rng.integers(width//5, width//2)), int(rng.integers(height//2, height*3//4))
    Triangle = np.array([[x, y-height//7], [x-width//7, y+height//7], [x+width//7, y+height//7]], np.int32)
    cv2.fillConvexPoly(mask, Triangle, 3)
    colors = np.array([[65, 72, 90], [210, 65, 50], [50, 185, 90], [65, 95, 220]])
    texture = rng.normal(0, 22, (height, width, 1)) + rng.normal(0, 6, (height, width, 3))
    rgb = np.clip(colors[mask]+texture+rng.uniform(-15, 15), 0, 255).astype(np.uint8)
    return rgb, mask


def MakeSynthetic(root, train_count=80, validation_count=16, test_count=16):
    from dataclasses import asdict
    from .calibration import StereoCamera
    root = Path(root)
    samples = []
    for split, count, seed_start in (("train", train_count, 1000), ("val", validation_count, 2000), ("test", test_count, 3000)):
        for index in range(count):
            rgb, mask = Shapes(seed_start+index)
            image_name, mask_name = f"images/{split}_{index:04}.png", f"masks/{split}_{index:04}.png"
            writeImage(root/image_name, rgb, rgb=True)
            writeImage(root/mask_name, mask)
            samples.append({"image": image_name, "mask": mask_name, "split": split})
    writeJson(root/"manifest.json", {"classes": ["background", "rectangle", "circle", "triangle"], "samples": samples})
    # A held-out textured scene with three disparities; forward splat near to far
    # with an explicit z buffer. Occlusions are left for the stereo filter to reject.
    left, mask = Shapes(4000, 192, 320)
    disparity = np.array([8, 16, 24, 16], np.float32)[mask]
    rng = np.random.default_rng(4444)
    right = rng.integers(30, 95, left.shape, np.uint8)
    z_buffer = np.full(left.shape[:2], -1., np.float32)
    for y in range(left.shape[0]):
        for x in range(left.shape[1]):
            xr = x-int(disparity[y, x])
            if xr >= 0 and disparity[y, x] >= z_buffer[y, xr]:
                right[y, xr] = left[y, x]
                z_buffer[y, xr] = disparity[y, x]
    scene = root/"stereo"
    writeImage(scene/"im0.png", left, rgb=True)
    writeImage(scene/"im1.png", right, rgb=True)
    writeImage(scene/"mask.png", mask)
    np.save(scene/"disp0.npy", disparity)
    writeJson(scene/"camera.json", asdict(StereoCamera(240., 240., 159.5, 95.5, 159.5, .12, 320, 192, 48)))
    return root/"manifest.json"
