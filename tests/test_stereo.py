import numpy as np
import pytest
from visionmesh.calibration import StereoCamera, LoadCamera
from visionmesh.stereo import Reproject, DenseDisparity, TriangulateGrid, DisparityMetrics
from visionmesh.io import ReadPfm


def TestDepthUnitsAndOffset():
    camera = StereoCamera(100, 100, 1, 1, 3, .2, 3, 3)
    points, valid = Reproject(np.full((3, 3), 8, np.float32), camera)
    assert valid.all()
    np.testing.assert_allclose(points[1, 1], [0, 0, 2])
    np.testing.assert_allclose(points[0, 0], [-.02, -.02, 2])


def TestResizePreservesDepth():
    camera = StereoCamera(100, 100, 2, 2, 6, .2, 6, 6)
    points, _ = Reproject(np.full((6, 6), 16, np.float32), camera)
    small, _ = Reproject(np.full((3, 3), 8, np.float32), camera.Scaled(3, 3))
    assert small[1, 1, 2] == pytest.approx(points[2, 2, 2])


def TestNonfiniteDepthMasked():
    camera = StereoCamera(100, 100, 0, 0, 0, .1, 3, 1)
    points, valid = Reproject(np.array([[np.nan, 0, -1]], np.float32), camera)
    assert not valid.any()
    assert np.isfinite(points).all()


def TestMeshDoesNotBridgeJump():
    y, x = np.indices((4, 4), dtype=np.float32)
    points = np.stack((x, y, np.ones_like(x)), axis=2)
    points[:, 2:, 2] = 2
    vertices, faces, _ = TriangulateGrid(points, np.ones((4, 4), bool), 1, .1)
    assert len(faces) == 12
    assert np.all(np.ptp(vertices[faces, 2], axis=1) == 0)


def TestStereoKnownTranslation():
    rng = np.random.default_rng(12)
    left = rng.integers(0, 255, (96, 256, 3), np.uint8)
    right = left.copy()
    right[:, :-12] = left[:, 12:]
    disparity, valid = DenseDisparity(left, right, 48)
    assert valid.mean() > .5
    assert np.median(np.abs(disparity[valid]-12)) < .2


def TestMetricsPenalizeMissing():
    metrics = DisparityMetrics(np.array([[3., 999.]]), np.array([[3., 3.]]), np.array([[True, False]]))
    assert metrics["mae_px"] == 0
    assert metrics["coverage"] == .5
    assert metrics["bad_or_missing_fraction"] == .5


def TestMiddleburyParser(tmp_path):
    path = tmp_path/"calib.txt"
    path.write_text("cam0=[100 0 4; 0 100 3; 0 0 1]\ncam1=[100 0 6; 0 100 3; 0 0 1]\nbaseline=120\nwidth=8\nheight=6\nndisp=32\ndoffs=2\n")
    camera = LoadCamera(path)
    assert camera.baseline_m == .12
    assert camera.doffs == 2


@pytest.mark.parametrize("endian,scale", [("<", -1), (">", 1)])
def TestPfmOrientationAndEndianness(tmp_path, endian, scale):
    values = np.array([[1, 2], [3, 4]], np.float32)
    path = tmp_path/"data.pfm"
    path.write_bytes(f"Pf\n2 2\n{scale}\n".encode()+np.flipud(values).astype(endian+"f4").tobytes())
    np.testing.assert_array_equal(ReadPfm(path), values)


def TestMatcherRejectsBadRange():
    image = np.zeros((64, 64, 3), np.uint8)
    with pytest.raises(ValueError):
        DenseDisparity(image, image, 64)
