import numpy as np
import pytest
import torch
from visionmesh import _native
from visionmesh.native import Analyze, TensorView


@pytest.fixture
def Triangle():
    return np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), np.array([[0, 1, 2]], np.int64)


def TestGeometryAndNormals(Triangle):
    vertices, faces = Triangle
    result = _native.Analyze(vertices, faces)
    assert result["stats"]["surface_area"] == pytest.approx(.5)
    assert result["stats"]["boundary_edges"] == 3
    np.testing.assert_allclose(result["normals"], [[0, 0, 1]]*3)


def TestTensorBridgeSharesStorage(Triangle):
    vertices, faces = map(torch.from_numpy, Triangle)
    view = TensorView(vertices, torch.float32)
    assert _native.BufferAddress(view) == vertices.data_ptr()
    vertices[1, 0] = 2
    assert view[1, 0] == 2
    result = Analyze(vertices, faces, torch.tensor([0, 1, 1]))
    assert result["stats"]["surface_area"] == 1
    assert result["input_pointer_matches"]
    assert len(result["segmentation_edges"]) == 2


def TestDetachedViewStillZeroCopy(Triangle):
    vertices = torch.from_numpy(Triangle[0])
    vertices.requires_grad = True
    assert TensorView(vertices, torch.float32).__array_interface__["data"][0] == vertices.data_ptr()


def TestWrongDtypeRejected(Triangle):
    with pytest.raises(TypeError):
        _native.Analyze(Triangle[0].astype(np.float64), Triangle[1])
    with pytest.raises(TypeError):
        _native.Analyze(Triangle[0], Triangle[1].astype(np.int32))


def TestStridedInputRejected(Triangle):
    with pytest.raises(TypeError):
        _native.Analyze(Triangle[0][:, ::-1], Triangle[1])
    with pytest.raises(ValueError):
        TensorView(torch.ones(3, 6)[:, ::2], torch.float32)


@pytest.mark.parametrize("faces", [[[-1, 1, 2]], [[0, 1, 3]]])
def TestInvalidIndices(Triangle, faces):
    with pytest.raises(IndexError):
        _native.Analyze(Triangle[0], np.array(faces, np.int64))


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def TestNonfiniteRejected(Triangle, value):
    Triangle[0][0, 0] = value
    with pytest.raises(ValueError):
        _native.Analyze(*Triangle)


def TestDegenerateAndNonmanifold():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0]], np.float32)
    faces = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4], [0, 0, 0]], np.int64)
    stats = _native.Analyze(vertices, faces)["stats"]
    assert stats["nonmanifold_edges"] == 1
    assert stats["degenerate_faces"] == 1
    assert not stats["closed_edge_manifold"]


def TestShapeAndLabelsRejected(Triangle):
    with pytest.raises(ValueError):
        _native.Analyze(Triangle[0].ravel(), Triangle[1])
    with pytest.raises(ValueError):
        _native.SegmentationEdges(*Triangle, np.array([0, 1], np.int64))


def TestEmptyMesh():
    result = _native.Analyze(np.empty((0, 3), np.float32), np.empty((0, 3), np.int64))
    assert result["normals"].shape == (0, 3)
    assert result["boundary_edges"].shape == (0, 2)
    assert result["stats"]["vertices"] == 0


def TestUnalignedInputRejected(Triangle):
    storage = bytearray(37)
    unaligned = np.ndarray((3, 3), dtype=np.float32, buffer=storage, offset=1)
    unaligned[:] = Triangle[0]
    with pytest.raises(ValueError):
        _native.Analyze(unaligned, Triangle[1])
