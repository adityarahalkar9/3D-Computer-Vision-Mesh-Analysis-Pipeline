import json
import numpy as np
import pytest
import torch
from visionmesh.datasets import MakeSynthetic, SegmentationDataset
from visionmesh.learning import Train, Evaluate, SegmentationMetrics, Infer
from visionmesh.pipeline import RunConfig
from visionmesh.io import readRgb


def TestIouAbsentClassAndConfusion():
    metrics = SegmentationMetrics(np.array([[2, 1, 0], [0, 3, 0], [0, 0, 0]]))
    assert metrics["pixel_accuracy"] == pytest.approx(5/6)
    assert metrics["mean_iou"] == pytest.approx((2/3+3/4)/2)
    assert metrics["per_class_iou"][2] is None


def TestEndToEndTrainingNativeExport(tmp_path):
    manifest = MakeSynthetic(tmp_path/"dataset", 8, 4, 4)
    checkpoint = Train(manifest, tmp_path/"training", epochs=1, batch_size=4, size=(48, 64))
    metrics = Evaluate(manifest, checkpoint)
    assert metrics["images"] == 4
    assert 0 <= metrics["mean_iou"] <= 1
    labels, classes = Infer(readRgb(tmp_path/"dataset/stereo/im0.png"), "tiny", checkpoint)
    assert labels.shape == (192, 320) and labels.dtype == torch.int64
    config = {"left": "dataset/stereo/im0.png", "right": "dataset/stereo/im1.png", "calibration": "dataset/stereo/camera.json",
              "ground_truth": "dataset/stereo/disp0.npy", "output": "output", "segmentation": "tiny",
              "checkpoint": "training/best.pt", "num_disparities": 48, "mesh_stride": 3}
    report = RunConfig(config, tmp_path)
    assert report["mesh"]["vertices"] > 100
    assert report["mesh"]["faces"] > 100
    assert report["zero_copy_input_pointer_verified"]
    assert report["disparity_metrics"]["mae_px"] < 1
    assert report["disparity_metrics"]["coverage"] > .4
    assert (tmp_path/"output/mesh.ply").stat().st_size > 1000
    assert json.loads((tmp_path/"output/report.json").read_text())["mesh"]["nonmanifold_edges"] == 0
    data = np.load(tmp_path/"output/reconstruction.npz")
    assert data["vertices"].dtype == np.float32
    assert data["faces"].dtype == np.int64


def TestSplitLeakageRejected(tmp_path):
    manifest = MakeSynthetic(tmp_path, 1, 1, 1)
    data = json.loads(manifest.read_text())
    data["samples"].append({**data["samples"][0], "split": "test"})
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="multiple splits"):
        SegmentationDataset(manifest, "train")
