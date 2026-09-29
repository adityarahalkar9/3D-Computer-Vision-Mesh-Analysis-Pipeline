import cv2
import numpy as np
from .calibration import StereoCamera


def DenseDisparity(left, right, num_disparities=128, block_size=5, min_disparity=0, lr_threshold=1.5):
    if left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3:
        raise ValueError("Stereo images must be equal-sized RGB arrays")
    if num_disparities < 16 or num_disparities % 16 or num_disparities + max(0, min_disparity) >= left.shape[1]:
        raise ValueError("num_disparities must be a positive multiple of 16 smaller than the image width minus min_disparity")
    if block_size < 3 or block_size % 2 != 1 or lr_threshold <= 0:
        raise ValueError("Use an odd block size >=3 and a positive consistency threshold")
    gray_l = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    gray_r = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
    # Same deterministic local contrast enhancement for both views.
    clahe = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8))
    gray_l, gray_r = clahe.apply(gray_l), clahe.apply(gray_r)
    def Match(a, b, minimum):
        matcher = cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=num_disparities,
            blockSize=block_size, P1=8*block_size**2, P2=32*block_size**2,
            disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=60, speckleRange=2,
            preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        return matcher.compute(a, b).astype(np.float32)/16.
    disp = Match(gray_l, gray_r, min_disparity)
    right_min = -min_disparity-num_disparities+1
    right_disp = Match(gray_r, gray_l, right_min)
    y, x = np.indices(disp.shape)
    xr = np.rint(x-disp).astype(np.int32)
    valid = (disp > min_disparity-1) & (xr >= 0) & (xr < disp.shape[1])
    sampled = right_disp[y, np.clip(xr, 0, disp.shape[1]-1)]
    valid &= (sampled > right_min-1) & (np.abs(disp+sampled) <= lr_threshold)
    return disp, valid


def Reproject(disparity, camera: StereoCamera, valid=None, max_depth_m=30.):
    camera.Validate()
    if disparity.shape != (camera.height, camera.width):
        raise ValueError("Disparity resolution and scaled camera disagree")
    denominator = disparity + camera.doffs
    mask = np.isfinite(disparity) & (denominator > 1e-6)
    if valid is not None:
        mask &= valid
    z = np.zeros(disparity.shape, np.float32)
    np.divide(camera.fx*camera.baseline_m, denominator, out=z, where=mask)
    mask &= (z > 0) & (z <= max_depth_m) & np.isfinite(z)
    y, x = np.indices(disparity.shape, dtype=np.float32)
    points = np.stack(((x-camera.cx)*z/camera.fx, (y-camera.cy)*z/camera.fy, z), axis=-1)
    points[~mask] = 0
    return points.astype(np.float32), mask


def TriangulateGrid(points, valid, stride=2, max_relative_depth_jump=.08):
    if stride < 1 or max_relative_depth_jump <= 0:
        raise ValueError("Mesh stride and relative depth tolerance must be positive")
    sample = points[::stride, ::stride]
    mask = valid[::stride, ::stride]
    h, w = mask.shape
    indices = np.full((h, w), -1, np.int64)
    indices[mask] = np.arange(mask.sum())
    if h < 2 or w < 2:
        return np.ascontiguousarray(sample[mask]), np.empty((0, 3), np.int64), mask
    a, b = indices[:-1, :-1].ravel(), indices[:-1, 1:].ravel()
    c, d = indices[1:, :-1].ravel(), indices[1:, 1:].ravel()
    triangles = np.concatenate((np.stack((a, c, b), axis=1), np.stack((b, c, d), axis=1)))
    triangles = triangles[(triangles >= 0).all(axis=1)]
    vertices = np.ascontiguousarray(sample[mask], dtype=np.float32)
    if len(triangles):
        depths = vertices[triangles, 2]
        # Do not bridge depth discontinuities into giant artificial triangles.
        triangles = triangles[(depths.max(axis=1)-depths.min(axis=1)) <= max_relative_depth_jump*depths.min(axis=1)]
    return vertices, np.ascontiguousarray(triangles, dtype=np.int64), mask


def SparseFeatures(left, right, camera, max_features=5000, ratio=.75, epipolar_px=1.5):
    orb = cv2.ORB_create(nfeatures=max_features)
    key_l, desc_l = orb.detectAndCompute(cv2.cvtColor(left, cv2.COLOR_RGB2GRAY), None)
    key_r, desc_r = orb.detectAndCompute(cv2.cvtColor(right, cv2.COLOR_RGB2GRAY), None)
    if desc_l is None or desc_r is None:
        return np.empty((0, 3), np.float32), np.empty((0, 2), np.float32), None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    reverse = {m.queryIdx: m.trainIdx for pair in matcher.knnMatch(desc_r, desc_l, k=2)
               if len(pair) == 2 for m, n in [pair] if m.distance < ratio*n.distance}
    matches = []
    for pair in matcher.knnMatch(desc_l, desc_r, k=2):
        if len(pair) != 2:
            continue
        m, n = pair
        a, b = key_l[m.queryIdx].pt, key_r[m.trainIdx].pt
        if m.distance < ratio*n.distance and reverse.get(m.trainIdx) == m.queryIdx and abs(a[1]-b[1]) <= epipolar_px and a[0]-b[0]+camera.doffs > .5:
            matches.append(m)
    # Calibrated epipolar filtering is more reliable here than re-estimating a
    # fundamental matrix on a planar synthetic scene.
    uv = np.array([key_l[m.queryIdx].pt for m in matches], np.float32).reshape(-1, 2)
    uv_r = np.array([key_r[m.trainIdx].pt for m in matches], np.float32).reshape(-1, 2)
    if len(matches):
        k0 = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1.]])
        k1 = k0.copy(); k1[0, 2] = camera.cx_right
        p0 = k0 @ np.column_stack((np.eye(3), np.zeros(3)))
        p1 = k1 @ np.column_stack((np.eye(3), [-camera.baseline_m, 0, 0]))
        homogeneous = cv2.triangulatePoints(p0, p1, uv.T, uv_r.T)
        usable = np.abs(homogeneous[3]) > 1e-8
        points = (homogeneous[:3, usable]/homogeneous[3, usable]).T
        usable_indices = np.flatnonzero(usable)
        keep = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
        uv, points = uv[usable_indices[keep]], points[keep].astype(np.float32)
    else:
        points = np.empty((0, 3), np.float32)
    visualization = cv2.drawMatches(left, key_l, right, key_r, matches[:120], None,
        matchColor=(40, 230, 100), singlePointColor=(120, 120, 120), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return points, uv, visualization


def DisparityMetrics(prediction, truth, valid, threshold=2.):
    reference = np.isfinite(truth) & (truth > 0)
    accepted = reference & valid & np.isfinite(prediction)
    count = int(accepted.sum())
    total = int(reference.sum())
    errors = np.abs(prediction[accepted]-truth[accepted])
    return {"reference_pixels": total, "evaluated_pixels": count,
            "coverage": count/total if total else None,
            "mae_px": float(errors.mean()) if count else None,
            "rmse_px": float(np.sqrt(np.mean(errors**2))) if count else None,
            "bad_pixel_threshold_px": threshold,
            "bad_pixel_fraction_on_valid": float((errors > threshold).mean()) if count else None,
            "bad_or_missing_fraction": float((total-count+np.count_nonzero(errors > threshold))/total) if total else None}
