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
from .io import readRgb, readPfm, writePly, writeImage, writeJson, overlay
from .learning import inferInstance
from .native import analyze, refineLabels3d, splitInstances3d
from .stereo import DenseDisparity, Reproject, TriangulateGrid, SparseFeatures, DisparityMetrics
from .stereo_onnx import OnnxStereoConfig, computeOnnxDisparity


def Run(config_file):
    config_file = Path(config_file).resolve()
    config = json.loads(config_file.read_text(encoding="utf-8"))
    return RunConfig(config, config_file.parent)


def RunConfig(config, base):
    base = Path(base)

    def resolvePath(key):
        return (base / config[key]).resolve()

    output = resolvePath("output")
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    left, right = readRgb(resolvePath("left")), readRgb(resolvePath("right"))
    camera = LoadCamera(resolvePath("calibration"))
    if left.shape != right.shape or left.shape[:2] != (camera.height, camera.width):
        raise ValueError("Image sizes must match calibration; resize through max_width, not externally")
    if config.get("rectify", False):
        left, right = RectifyPair(left, right, resolvePath("calibration"))
    original_shape = left.shape[:2]
    max_width = int(config.get("max_width", 960))
    if max_width < 64:
        raise ValueError("max_width must be at least 64")
    if left.shape[1] > max_width:
        width = max_width
        height = round(left.shape[0] * width / left.shape[1])
        left, right = [cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA) for image in (left, right)]
        camera = camera.Scaled(width, height)

    stereo_backend = config.get("stereo_backend", "sgbm")
    if stereo_backend == "onnx":
        if not config.get("stereo_onnx_model"):
            raise ValueError("stereo_backend='onnx' requires 'stereo_onnx_model' in config")
        onnx_cfg = OnnxStereoConfig(
            model_path=str(resolvePath("stereo_onnx_model")),
            pad_divisor=int(config.get("stereo_pad_divisor", 32)),
            normalization=str(config.get("stereo_normalization", "imagenet")),
            device=str(config.get("device", "auto")),
            min_disparity=float(config.get("min_disparity", 0.5)),
            max_disparity=float(config.get("max_disparity", 256.0)),
            lr_check=bool(config.get("stereo_lr_check", False)),
            lr_threshold=float(config.get("lr_threshold", 1.5)),
        )
        disparity, valid = computeOnnxDisparity(left, right, onnx_cfg)
    elif stereo_backend == "sgbm":
        raw_disparities = int(config.get("num_disparities", camera.ndisp))
        if "num_disparities" not in config:
            raw_disparities = min(raw_disparities, max(16, ((left.shape[1] // 2) // 16) * 16))
        disparity, valid = DenseDisparity(
            left,
            right,
            raw_disparities,
            int(config.get("block_size", 5)),
            int(config.get("min_disparity", 0)),
            float(config.get("lr_threshold", 1.5)),
        )
    else:
        raise ValueError(f"Unknown stereo_backend: {stereo_backend}")

    points, valid = Reproject(disparity, camera, valid, float(config.get("max_depth_m", 30.0)))
    stereo_seconds = time.perf_counter() - start

    segmentation_start = time.perf_counter()
    checkpoint = resolvePath("checkpoint") if config.get("checkpoint") else None
    mode = config.get("segmentation", "none")
    seg = inferInstance(
        left,
        mode=mode,
        checkpoint=checkpoint,
        device=config.get("device", "cpu"),
        score_threshold=float(config.get("score_threshold", 0.5)),
        mask_threshold=float(config.get("mask_threshold", 0.5)),
    )
    labels = seg.class_labels
    classes = seg.classes
    segmentation_seconds = time.perf_counter() - segmentation_start

    stride = int(config.get("mesh_stride", 3))
    max_depth_jump = float(config.get("max_relative_depth_jump", 0.08))
    vertices, faces, sampled_mask = TriangulateGrid(points, valid, stride, max_depth_jump)
    if len(vertices) == 0:
        raise ValueError("No valid reconstructed points. Check image order, calibration, search range, texture, and depth limit")

    colors = np.ascontiguousarray(left[::stride, ::stride][sampled_mask])
    mask_tensor = torch.from_numpy(sampled_mask)
    raw_vertex_labels = labels[::stride, ::stride][mask_tensor].contiguous()
    raw_vertex_instances = seg.instance_labels[::stride, ::stride][mask_tensor].contiguous()
    vertex_tensor, face_tensor = torch.from_numpy(vertices), torch.from_numpy(faces)

    native_start = time.perf_counter()
    refinement_stats = {"enabled": False, "reassigned_vertices": 0, "absorbed_islands": 0}
    if config.get("refine_labels_3d", True) and mode != "none":
        refined = refineLabels3d(
            vertex_tensor,
            face_tensor,
            raw_vertex_labels,
            iterations=int(config.get("refine_iterations", 2)),
            min_component_vertices=int(config.get("refine_min_component_vertices", 12)),
            max_relative_depth_jump=max_depth_jump,
        )
        vertex_labels = torch.from_numpy(refined["refined_labels"]).contiguous()
        refinement_stats = {
            "enabled": True,
            "reassigned_vertices": int(refined["reassigned_vertices"]),
            "absorbed_islands": int(refined["absorbed_islands"]),
        }
    else:
        vertex_labels = raw_vertex_labels

    # If 2D model was semantic-only (or after 3D refinement), split disconnected 3D instances cleanly.
    if mode == "instance_pretrained":
        vertex_instances = raw_vertex_instances
        unique_inst = np.unique(vertex_instances.numpy())
        unique_inst = unique_inst[unique_inst > 0]
        instance_summary = {
            "source": "2d_mask_rcnn",
            "instance_count": int(len(unique_inst)),
            "instances_2d": seg.instances,
        }
    elif mode != "none":
        split_res = splitInstances3d(
            vertex_tensor,
            face_tensor,
            vertex_labels,
            min_instance_vertices=int(config.get("min_instance_vertices", 16)),
        )
        vertex_instances = torch.from_numpy(split_res["instance_ids"]).contiguous()
        instance_summary = {
            "source": "3d_connected_components",
            "instance_count": int(split_res["instance_count"]),
            "instance_classes": [int(c) for c in split_res["instance_classes"]],
            "instance_vertex_counts": [int(c) for c in split_res["instance_counts"]],
        }
    else:
        vertex_instances = raw_vertex_instances
        instance_summary = {"source": "none", "instance_count": 0}

    analysis = analyze(vertex_tensor, face_tensor, vertex_labels)
    native_seconds = time.perf_counter() - native_start

    binary_ply = bool(config.get("binary_ply", True))
    writePly(output / "mesh.ply", vertices, faces, colors, vertex_labels.numpy(), binary=binary_ply)
    sparse, uv, matches_image = SparseFeatures(left, right, camera)
    sparse_colors = left[
        np.clip(np.rint(uv[:, 1]).astype(int), 0, left.shape[0] - 1),
        np.clip(np.rint(uv[:, 0]).astype(int), 0, left.shape[1] - 1),
    ]
    writePly(output / "sparse.ply", sparse, np.empty((0, 3), np.int64), sparse_colors, binary=binary_ply)
    if matches_image is not None:
        writeImage(output / "features.png", matches_image, rgb=True)
    writeImage(output / "left.png", left, rgb=True)
    writeImage(output / "segmentation.png", labels.numpy().astype(np.uint8))
    writeImage(output / "overlay.png", overlay(left, labels.numpy()), rgb=True)

    normalized = np.zeros(valid.shape, np.uint8)
    if valid.any():
        lo, hi = np.percentile(disparity[valid], [2, 98])
        normalized[valid] = np.clip((disparity[valid] - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    writeImage(output / "disparity.png", colored)

    np.savez_compressed(
        output / "reconstruction.npz",
        vertices=vertices,
        faces=faces,
        colors=colors,
        labels=vertex_labels.numpy(),
        raw_labels=raw_vertex_labels.numpy(),
        instance_ids=vertex_instances.numpy(),
        normals=analysis["normals"],
        boundary_edges=analysis["boundary_edges"],
        segmentation_edges=analysis["segmentation_edges"],
        disparity=disparity,
        valid=valid,
        depth_m=points[:, :, 2],
    )

    report = {
        "config": config,
        "coordinate_system": "left rectified camera: x right, y down, z forward; metres",
        "stereo_backend": stereo_backend,
        "camera": asdict(camera),
        "mesh": analysis["stats"],
        "sparse_points": len(sparse),
        "segmentation_mode": mode,
        "classes": classes,
        "label_refinement_3d": refinement_stats,
        "instances": instance_summary,
        "segmentation_crossing_edges": len(analysis["segmentation_edges"]),
        "class_vertex_counts": torch.bincount(vertex_labels, minlength=len(classes)).tolist(),
        "zero_copy_input_pointer_verified": analysis["input_pointer_matches"],
        "valid_depth_fraction": float(valid.mean()),
        "timings_seconds": {
            "stereo": stereo_seconds,
            "segmentation": segmentation_seconds,
            "native_analysis": native_seconds,
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "torch": str(torch.__version__),
        },
    }
    if config.get("ground_truth"):
        if config.get("rectify", False):
            raise ValueError("Ground-truth evaluation expects already rectified dataset coordinates; omit ground_truth when rectifying raw captures")
        gt_path = resolvePath("ground_truth")
        truth = np.load(gt_path, allow_pickle=False) if gt_path.suffix == ".npy" else readPfm(gt_path)
        if truth.shape != original_shape:
            raise ValueError("Ground-truth disparity must match the original image resolution")
        if truth.shape != disparity.shape:
            scale = disparity.shape[1] / truth.shape[1]
            truth = cv2.resize(truth, (camera.width, camera.height), interpolation=cv2.INTER_NEAREST) * scale
        report["disparity_metrics"] = DisparityMetrics(disparity, truth, valid)

    report["input_sha256"] = {key: hashlib.sha256(resolvePath(key).read_bytes()).hexdigest() for key in ("left", "right", "calibration")}
    report["timings_seconds"]["total"] = time.perf_counter() - start
    writeJson(output / "report.json", report)
    writeJson(output / "config.resolved.json", {**config, **{key: str(resolvePath(key)) for key in ("left", "right", "calibration", "output")}})
    print(f"Wrote {len(vertices):,} vertices and {len(faces):,} triangles to {output/'mesh.ply'}", flush=True)
    print(f"Zero-copy input verified: {analysis['input_pointer_matches']}", flush=True)
    return report
