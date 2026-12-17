import numpy as np
import pytest
import torch
from visionmesh.learning import connectedInstancesFromSemantic
from visionmesh.native import refineLabels3d, splitInstances3d
from visionmesh.stereo_onnx import padToDivisor, preprocessStereoTensor


def _flatGrid(rows: int, cols: int, z: float = 2.0, x_offset: float = 0.0):
    y, x = np.mgrid[0:rows, 0:cols]
    verts = np.stack([x_offset + x * 0.05, y * 0.05, np.full_like(x, z, dtype=np.float32)], axis=-1)
    verts = np.ascontiguousarray(verts.reshape(-1, 3), dtype=np.float32)
    idx = np.arange(rows * cols, dtype=np.int64).reshape(rows, cols)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = np.ascontiguousarray(np.concatenate([np.stack([a, c, b], axis=1), np.stack([b, c, d], axis=1)], axis=0))
    return verts, faces


def testRefineLabels3dCleansSpecksAndRespectsDepthJump():
    verts, faces = _flatGrid(6, 6, z=2.0)
    verts[0, 2] = 4.0  # Strong depth discontinuity at vertex 0
    labels = np.ones(len(verts), dtype=np.int64)
    labels[0] = 3      # Must survive due to depth barrier
    labels[14] = 2     # Noise speck on smooth surface

    res = refineLabels3d(
        torch.from_numpy(verts),
        torch.from_numpy(faces),
        torch.from_numpy(labels),
        iterations=2,
        min_component_vertices=4,
        max_relative_depth_jump=0.08,
    )
    refined = res["refined_labels"]
    assert refined[0] == 3
    assert refined[14] == 1
    assert res["reassigned_vertices"] == 1


def testSplitInstances3dSeparatesDisconnectedObjects():
    v1, f1 = _flatGrid(4, 4, z=1.5, x_offset=0.0)
    v2, f2 = _flatGrid(4, 4, z=1.5, x_offset=1.0)
    verts = np.ascontiguousarray(np.concatenate([v1, v2], axis=0))
    faces = np.ascontiguousarray(np.concatenate([f1, f2 + len(v1)], axis=0))
    class_labels = np.full(len(verts), 5, dtype=np.int64)

    res = splitInstances3d(
        torch.from_numpy(verts),
        torch.from_numpy(faces),
        torch.from_numpy(class_labels),
        min_instance_vertices=8,
        background_label=0,
    )
    assert res["instance_count"] == 2
    assert res["instance_classes"] == [5, 5]
    assert res["instance_ids"][0] != res["instance_ids"][len(v1)]


def testConnectedInstancesFromSemanticSplitsTwoBlobs():
    class_map = np.zeros((64, 64), dtype=np.int64)
    class_map[5:20, 5:20] = 1
    class_map[40:55, 40:55] = 1
    conf_map = np.full((64, 64), 0.9, dtype=np.float32)

    inst_map, instances = connectedInstancesFromSemantic(class_map, conf_map, ["bg", "box"], min_pixels=32)
    assert len(instances) == 2
    assert inst_map[10, 10] != inst_map[45, 45]
    assert all(item["class_name"] == "box" for item in instances)


def testOnnxStereoPaddingAndNormalization():
    rgb = np.full((100, 150, 3), 128, dtype=np.uint8)
    padded, ph, pw = padToDivisor(rgb, 32)
    assert padded.shape == (128, 160, 3)
    assert (ph, pw) == (28, 10)

    t_unit = preprocessStereoTensor(padded, "unit")
    assert t_unit.shape == (1, 3, 128, 160)
    assert t_unit.dtype == np.float32
    assert np.isclose(t_unit.mean(), 128.0 / 255.0, atol=1e-4)

    t_imgnet = preprocessStereoTensor(padded, "imagenet")
    assert t_imgnet.shape == (1, 3, 128, 160)
    assert np.isfinite(t_imgnet).all()
