from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import time
import cv2
import numpy as np
import torch
from .calibration import LoadCamera, RectifyPair
from .io import ReadRgb, ReadPfm, WritePly, WriteImage, WriteJson, Overlay
from .learning import Infer
from .native import Analyze
from .stereo import DenseDisparity, Reproject, TriangulateGrid, SparseFeatures, DisparityMetrics


def Run(config_file):
    config_file = Path(config_file).resolve()
    config = json.loads(config_file.read_text(encoding="utf-8"))
    return RunConfig(config, config_file.parent)


def RunConfig(config, base):
    base = Path(base)
    def ResolvePath(key):
        return (base/config[key]).resolve()
    output = ResolvePath("output")
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    left, right = ReadRgb(ResolvePath("left")), ReadRgb(ResolvePath("right"))
    camera = LoadCamera(ResolvePath("calibration"))
    if left.shape != right.shape or left.shape[:2] != (camera.height, camera.width):
        raise ValueError("Image sizes must match calibration; resize through max_width, not externally")
    if config.get("rectify", False):
        left, right = RectifyPair(left, right, ResolvePath("calibration"))
    original_shape = left.shape[:2]
    max_width = int(config.get("max_width", 960))
    if max_width < 64:
        raise ValueError("max_width must be at least 64")
    if left.shape[1] > max_width:
        width = max_width
        height = round(left.shape[0]*width/left.shape[1])
        left, right = [cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA) for image in (left, right)]
        camera = camera.Scaled(width, height)
    raw_disparities = int(config.get("num_disparities", camera.ndisp))
    # Explicit user settings fail instead of silently changing the search range.
    if "num_disparities" not in config:
        raw_disparities = min(raw_disparities, max(16, ((left.shape[1]//2)//16)*16))
    disparity, valid = DenseDisparity(left, right, raw_disparities,
        int(config.get("block_size", 5)), int(config.get("min_disparity", 0)), float(config.get("lr_threshold", 1.5)))
    points, valid = Reproject(disparity, camera, valid, float(config.get("max_depth_m", 30.)))
    stereo_seconds = time.perf_counter()-start
    segmentation_start = time.perf_counter()
    checkpoint = ResolvePath("checkpoint") if config.get("checkpoint") else None
    mode = config.get("segmentation", "none")
    labels, classes = Infer(left, mode, checkpoint, config.get("device", "cpu"))
    segmentation_seconds = time.perf_counter()-segmentation_start
    stride = int(config.get("mesh_stride", 3))
    vertices, faces, sampled_mask = TriangulateGrid(points, valid, stride, float(config.get("max_relative_depth_jump", .08)))
    if len(vertices) == 0:
        raise ValueError("No valid reconstructed points. Check image order, calibration, search range, texture, and depth limit")
    colors = np.ascontiguousarray(left[::stride, ::stride][sampled_mask])
    # Indexing allocates the vertex-label selection ONCE in Python. The tensor
    # passed into pybind11 is borrowed without another data copy.
    vertex_labels = labels[::stride, ::stride][torch.from_numpy(sampled_mask)].contiguous()
    vertex_tensor, face_tensor = torch.from_numpy(vertices), torch.from_numpy(faces)
    native_start = time.perf_counter()
    analysis = Analyze(vertex_tensor, face_tensor, vertex_labels)
    native_seconds = time.perf_counter()-native_start
    WritePly(output/"mesh.ply", vertices, faces, colors, vertex_labels.numpy())
    sparse, uv, matches_image = SparseFeatures(left, right, camera)
    sparse_colors = left[np.clip(np.rint(uv[:, 1]).astype(int), 0, left.shape[0]-1),
                         np.clip(np.rint(uv[:, 0]).astype(int), 0, left.shape[1]-1)]
    WritePly(output/"sparse.ply", sparse, np.empty((0, 3), np.int64), sparse_colors)
    if matches_image is not None:
        WriteImage(output/"features.png", matches_image, rgb=True)
    WriteImage(output/"left.png", left, rgb=True)
    WriteImage(output/"segmentation.png", labels.numpy().astype(np.uint8))
    WriteImage(output/"overlay.png", Overlay(left, labels.numpy()), rgb=True)
    normalized = np.zeros(valid.shape, np.uint8)
    if valid.any():
        lo, hi = np.percentile(disparity[valid], [2, 98])
        normalized[valid] = np.clip((disparity[valid]-lo)*255/max(hi-lo, 1), 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    WriteImage(output/"disparity.png", colored)
    np.savez_compressed(output/"reconstruction.npz", vertices=vertices, faces=faces, colors=colors,
                        labels=vertex_labels.numpy(), normals=analysis["normals"],
                        boundary_edges=analysis["boundary_edges"], segmentation_edges=analysis["segmentation_edges"],
                        disparity=disparity, valid=valid, depth_m=points[:, :, 2])
    report = {"config": config, "coordinate_system": "left rectified camera: x right, y down, z forward; metres",
              "camera": asdict(camera), "mesh": analysis["stats"], "sparse_points": len(sparse),
              "segmentation_mode": mode, "classes": classes,
              "segmentation_crossing_edges": len(analysis["segmentation_edges"]),
              "class_vertex_counts": torch.bincount(vertex_labels, minlength=len(classes)).tolist(),
              "zero_copy_input_pointer_verified": analysis["input_pointer_matches"],
              "valid_depth_fraction": float(valid.mean()),
              "timings_seconds": {"stereo": stereo_seconds, "segmentation": segmentation_seconds, "native_analysis": native_seconds},
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__, "torch": str(torch.__version__)}}
    if config.get("ground_truth"):
        if config.get("rectify", False):
            raise ValueError("Ground-truth evaluation expects already rectified dataset coordinates; omit ground_truth when rectifying raw captures")
        gt_path = ResolvePath("ground_truth")
        truth = np.load(gt_path, allow_pickle=False) if gt_path.suffix == ".npy" else ReadPfm(gt_path)
        if truth.shape != original_shape:
            raise ValueError("Ground-truth disparity must match the original image resolution")
        if truth.shape != disparity.shape:
            scale = disparity.shape[1]/truth.shape[1]
            truth = cv2.resize(truth, (camera.width, camera.height), interpolation=cv2.INTER_NEAREST)*scale
        report["disparity_metrics"] = DisparityMetrics(disparity, truth, valid)
    report["input_sha256"] = {key: hashlib.sha256(ResolvePath(key).read_bytes()).hexdigest() for key in ("left", "right", "calibration")}
    report["timings_seconds"]["total"] = time.perf_counter()-start
    WriteJson(output/"report.json", report)
    WriteJson(output/"config.resolved.json", {**config, **{key: str(ResolvePath(key)) for key in ("left", "right", "calibration", "output")}})
    print(f"Wrote {len(vertices):,} vertices and {len(faces):,} triangles to {output/'mesh.ply'}", flush=True)
    print(f"Zero-copy input verified: {analysis['input_pointer_matches']}", flush=True)
    return report
