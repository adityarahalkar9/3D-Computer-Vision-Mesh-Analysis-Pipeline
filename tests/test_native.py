import numpy as np
import pytest
import torch
from visionmesh import _native
from visionmesh.io import writePly
from visionmesh.native import analyze, readMesh, tensorView


@pytest.fixture
def triangle():
    return np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), np.array([[0, 1, 2]], np.int64)


def testGeometryAndNormals(triangle):
    vertices, faces = triangle
    result = _native.analyze(vertices, faces)
    assert result["stats"]["surface_area"] == pytest.approx(0.5)
    assert result["stats"]["boundary_edges"] == 3
    np.testing.assert_allclose(result["normals"], [[0, 0, 1]] * 3)


def testTensorBridgeSharesStorage(triangle):
    vertices, faces = map(torch.from_numpy, triangle)
    view = tensorView(vertices, torch.float32)
    assert _native.bufferAddress(view) == vertices.data_ptr()
    vertices[1, 0] = 2
    assert view[1, 0] == 2
    result = analyze(vertices, faces, torch.tensor([0, 1, 1]))
    assert result["stats"]["surface_area"] == 1
    assert result["input_pointer_matches"]
    assert len(result["segmentation_edges"]) == 2


def testDetachedViewStillZeroCopy(triangle):
    vertices = torch.from_numpy(triangle[0])
    vertices.requires_grad = True
    assert tensorView(vertices, torch.float32).__array_interface__["data"][0] == vertices.data_ptr()


def testWrongDtypeRejected(triangle):
    with pytest.raises(TypeError):
        _native.analyze(triangle[0].astype(np.float64), triangle[1])
    with pytest.raises(TypeError):
        _native.analyze(triangle[0], triangle[1].astype(np.int32))


def testStridedInputRejected(triangle):
    with pytest.raises(TypeError):
        _native.analyze(triangle[0][:, ::-1], triangle[1])
    with pytest.raises(ValueError):
        tensorView(torch.ones(3, 6)[:, ::2], torch.float32)


@pytest.mark.parametrize("faces", [[[-1, 1, 2]], [[0, 1, 3]]])
def testInvalidIndices(triangle, faces):
    with pytest.raises(IndexError):
        _native.analyze(triangle[0], np.array(faces, np.int64))


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def testNonfiniteRejected(triangle, value):
    triangle[0][0, 0] = value
    with pytest.raises(ValueError):
        _native.analyze(*triangle)


def testDegenerateAndNonmanifold():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0]], np.float32)
    faces = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4], [0, 0, 0]], np.int64)
    stats = _native.analyze(vertices, faces)["stats"]
    assert stats["nonmanifold_edges"] == 1
    assert stats["degenerate_faces"] == 1
    assert not stats["closed_edge_manifold"]


def testShapeAndLabelsRejected(triangle):
    with pytest.raises(ValueError):
        _native.analyze(triangle[0].ravel(), triangle[1])
    with pytest.raises(ValueError):
        _native.segmentationEdges(*triangle, np.array([0, 1], np.int64))


def testEmptyMesh():
    result = _native.analyze(np.empty((0, 3), np.float32), np.empty((0, 3), np.int64))
    assert result["normals"].shape == (0, 3)
    assert result["boundary_edges"].shape == (0, 2)
    assert result["stats"]["vertices"] == 0


def testUnalignedInputRejected(triangle):
    storage = bytearray(37)
    unaligned = np.ndarray((3, 3), dtype=np.float32, buffer=storage, offset=1)
    unaligned[:] = triangle[0]
    with pytest.raises(ValueError):
        _native.analyze(unaligned, triangle[1])


def testBinaryPlyPythonToCppRoundtrip(tmp_path, triangle):
    vertices, faces = triangle
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
    labels = np.array([0, 1, 2], np.int64)
    path = tmp_path / "binary_mesh.ply"
    writePly(path, vertices, faces, colors, labels, binary=True)
    loaded = readMesh(path)
    np.testing.assert_allclose(loaded["vertices"], vertices)
    np.testing.assert_array_equal(loaded["faces"], faces)
    np.testing.assert_array_equal(loaded["labels"], labels)
