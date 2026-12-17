from dataclasses import dataclass, replace
from pathlib import Path
import glob
import json
import cv2
import numpy as np
from .io import readRgb, writeImage, writeJson


@dataclass(frozen=True)
class StereoCamera:
    fx: float
    fy: float
    cx: float
    cy: float
    cx_right: float
    baseline_m: float
    width: int
    height: int
    ndisp: int = 128

    @property
    def doffs(self):
        return self.cx_right - self.cx

    def Scaled(self, width, height):
        sx, sy = width / self.width, height / self.height
        return replace(self, fx=self.fx*sx, fy=self.fy*sy, cx=self.cx*sx,
                       cy=self.cy*sy, cx_right=self.cx_right*sx, width=width, height=height,
                       ndisp=max(16, int(np.ceil(self.ndisp*sx/16))*16))

    def Validate(self):
        values = (self.fx, self.fy, self.cx, self.cy, self.cx_right, self.baseline_m)
        if not np.isfinite(values).all() or min(self.fx, self.fy, self.baseline_m, self.width, self.height) <= 0:
            raise ValueError("Invalid rectified camera parameters")
        return self


def LoadCamera(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if "rectified" in data:
            data = data["rectified"]
        return StereoCamera(**data).Validate()
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    def Matrix(key):
        return np.array([[float(x) for x in row.split()] for row in values[key].strip("[]").split(";")])
    left, right = Matrix("cam0"), Matrix("cam1")
    if left.shape != (3, 3) or right.shape != (3, 3):
        raise ValueError("Expected two 3x3 Middlebury intrinsics")
    if not np.allclose([left[0, 0], left[1, 1], left[1, 2]], [right[0, 0], right[1, 1], right[1, 2]], rtol=1e-4, atol=.05):
        raise ValueError("Only horizontally rectified cameras with matching focal lengths/cy are supported")
    camera = StereoCamera(left[0, 0], left[1, 1], left[0, 2], left[1, 2], right[0, 2],
                          float(values["baseline"])/1000, int(values["width"]), int(values["height"]), int(values.get("ndisp", 128)))
    if "doffs" in values and abs(camera.doffs - float(values["doffs"])) > .1:
        raise ValueError("Inconsistent Middlebury disparity offset")
    return camera.Validate()


def Detect(paths, board, square_m):
    object_points = np.zeros((board[0]*board[1], 3), np.float32)
    object_points[:, :2] = np.mgrid[0:board[0], 0:board[1]].T.reshape(-1, 2) * square_m
    observations, rejected, size = {}, [], None
    for path in paths:
        rgb = readRgb(path)
        current = (rgb.shape[1], rgb.shape[0])
        if size is not None and size != current:
            raise ValueError("All calibration images must have the same resolution")
        size = current
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        found, corners = cv2.findChessboardCornersSB(gray, board, cv2.CALIB_CB_NORMALIZE_IMAGE)
        if found:
            observations[str(path)] = corners.astype(np.float32)
        else:
            rejected.append(str(path))
    return object_points, observations, rejected, size


def Calibrate(left_glob, output, board=(9, 6), square_m=.025, right_glob=None):
    from dataclasses import asdict
    if min(board) < 2 or not np.isfinite(square_m) or square_m <= 0:
        raise ValueError("Need at least 2x2 inner corners and a positive square size in metres")
    left_paths = sorted(glob.glob(left_glob))
    if len(left_paths) < 6:
        raise ValueError("At least six views are required; use 15-25 varied views in practice")
    obj, left, rejected, size = Detect(left_paths, board, square_m)
    if len(left) < 6:
        raise ValueError(f"Detected corners in only {len(left)} images; check INNER corner dimensions")
    objects = [obj] * len(left)
    rms, k, d, rotations, translations = cv2.calibrateCamera(objects, list(left.values()), size, None, None)
    errors = []
    for corners, rotation, translation in zip(left.values(), rotations, translations):
        projected, _ = cv2.projectPoints(obj, rotation, translation, k, d)
        errors.append(float(np.sqrt(np.mean(np.sum((projected-corners)**2, axis=2)))))
    data = {"kind": "mono", "image_size": list(size), "K": k.tolist(), "D": d.ravel().tolist(),
            "rms_px": rms, "per_view_rms_px": dict(zip(left, errors)), "rejected": rejected,
            "board_inner_corners": list(board), "square_m": square_m}
    if right_glob:
        right_paths = sorted(glob.glob(right_glob))
        if len(right_paths) != len(left_paths):
            raise ValueError("Left and right lists must contain the same number of synchronized, equally sorted captures")
        _, right, rejected_r, size_r = Detect(right_paths, board, square_m)
        if size_r != size:
            raise ValueError("Stereo image sizes differ")
        paired = [(left[l], right[r]) for l, r in zip(left_paths, right_paths) if l in left and r in right]
        if len(paired) < 6:
            raise ValueError("Need at least six jointly detected stereo views")
        lpoints, rpoints = zip(*paired)
        objects = [obj] * len(paired)
        _, kr, dr, _, _ = cv2.calibrateCamera(objects, list(rpoints), size, None, None)
        srms, k, d, kr, dr, rotation, translation, _, _ = cv2.stereoCalibrate(
            objects, list(lpoints), list(rpoints), k, d, kr, dr, size,
            flags=cv2.CALIB_FIX_INTRINSIC,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-7))
        r0, r1, p0, p1, q, roi0, roi1 = cv2.stereoRectify(k, d, kr, dr, size, rotation, translation,
                                                           flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        # Dense matcher assumes left camera then right camera, horizontal baseline.
        if p1[0, 3] >= 0 or abs(p1[1, 3]) > 1e-8:
            raise ValueError("Use a horizontal stereo rig with the physical right camera as --right")
        camera = StereoCamera(p0[0, 0], p0[1, 1], p0[0, 2], p0[1, 2], p1[0, 2], -p1[0, 3]/p1[0, 0], *size)
        data.update(kind="stereo", stereo_rms_px=srms, K=k.tolist(), D=d.ravel().tolist(),
                    K_right=kr.tolist(), D_right=dr.ravel().tolist(), R=rotation.tolist(), T_m=translation.ravel().tolist(),
                    R0=r0.tolist(), R1=r1.tolist(), P0=p0.tolist(), P1=p1.tolist(), Q=q.tolist(),
                    roi0=list(roi0), roi1=list(roi1), rectified=asdict(camera), rejected_right=rejected_r,
                    paired_views=len(paired))
    writeJson(output, data)
    return data


def RectifyPair(left, right, calibration_file):
    data = json.loads(Path(calibration_file).read_text(encoding="utf-8"))
    if data.get("kind") != "stereo":
        raise ValueError("Rectification needs the output of paired stereo calibration")
    size = tuple(data["image_size"])
    if (left.shape[1], left.shape[0]) != size or right.shape != left.shape:
        raise ValueError("Capture dimensions differ from calibration dimensions")
    outputs = []
    for image, k, d, r, p in ((left, "K", "D", "R0", "P0"), (right, "K_right", "D_right", "R1", "P1")):
        maps = cv2.initUndistortRectifyMap(np.array(data[k]), np.array(data[d]), np.array(data[r]), np.array(data[p]), size, cv2.CV_32FC1)
        outputs.append(cv2.remap(image, *maps, cv2.INTER_LINEAR))
    return outputs
