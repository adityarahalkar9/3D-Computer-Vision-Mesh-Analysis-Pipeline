import cv2
import numpy as np
import pytest
from visionmesh.calibration import Calibrate, LoadCamera, RectifyPair
from visionmesh.io import writeImage, readRgb


def TestCalibrationRecoversSyntheticStereoRig(tmp_path):
    k = np.array([[650., 0, 320], [0, 650., 240], [0, 0, 1]])
    square = .035
    for i in range(10):
        rotation = np.array([-.22+.05*i, .22*np.sin(i), -.15+.035*i])
        translation = np.array([-.12+.018*np.sin(i), -.09+.015*np.cos(i), .72+.025*i])
        for side, offset in (("left", 0.), ("right", -.1)):
            image = np.full((480, 640, 3), 180, np.uint8)
            t = translation.copy(); t[0] += offset
            for y in range(-1, 6):
                for x in range(-1, 9):
                    corners = np.array([[x, y, 0], [x+1, y, 0], [x+1, y+1, 0], [x, y+1, 0]], float)*square
                    projected, _ = cv2.projectPoints(corners, rotation, t, k, np.zeros(5))
                    color = 10 if (x+y) % 2 == 0 else 245
                    cv2.fillConvexPoly(image, np.rint(projected).astype(np.int32), (color,)*3, cv2.LINE_AA)
            writeImage(tmp_path/side/f"{i:02}.png", image)
    output = tmp_path/"stereo.json"
    result = Calibrate(str(tmp_path/"left/*.png"), output, (9, 6), square, str(tmp_path/"right/*.png"))
    assert result["rms_px"] < .8
    assert result["stereo_rms_px"] < 1.
    assert result["K"][0][0] == pytest.approx(650, rel=.15)
    camera = LoadCamera(output)
    assert camera.baseline_m == pytest.approx(.1, rel=.08)
    pair = RectifyPair(readRgb(tmp_path/"left/00.png"), readRgb(tmp_path/"right/00.png"), output)
    assert pair[0].shape == pair[1].shape == (480, 640, 3)
