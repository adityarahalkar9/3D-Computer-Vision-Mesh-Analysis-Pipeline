import json
from pathlib import Path
import cv2
import numpy as np


def readRgb(path):
    # imdecode/fromfile also supports Unicode Windows paths.
    image = cv2.imdecode(np.fromfile(Path(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def writeImage(path, image, rgb=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rgb:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    encoded.tofile(path)


def writeJson(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def readPfm(path):
    """PFM stores rows bottom-to-top and encodes endianness in the scale sign."""
    with Path(path).open("rb") as stream:
        header = stream.readline().decode("ascii").strip()
        if header not in ("Pf", "PF"):
            raise ValueError("Not a PFM file")
        line = stream.readline()
        while line.startswith(b"#"):
            line = stream.readline()
        width, height = map(int, line.split())
        scale = float(stream.readline())
        if width < 1 or height < 1 or not np.isfinite(scale) or scale == 0:
            raise ValueError("Invalid PFM header")
        channels = 3 if header == "PF" else 1
        data = np.frombuffer(stream.read(), dtype="<f4" if scale < 0 else ">f4")
        if data.size != width * height * channels:
            raise ValueError("Truncated or oversized PFM")
        shape = (height, width, channels) if channels == 3 else (height, width)
        return np.flipud(data.reshape(shape)).astype(np.float32) * abs(scale)


def palette(count=256):
    colors = np.zeros((count, 3), np.uint8)
    # Pascal VOC bit-interleaved palette; identical implementation in viewer.
    for i in range(count):
        value = i
        for bit in range(8):
            for channel in range(3):
                colors[i, channel] |= ((value >> channel) & 1) << (7 - bit)
            value >>= 3
    return colors


def overlay(rgb, labels):
    colors = palette()[labels % 256]
    result = np.round(rgb.astype(float) * 0.55 + colors * 0.45).astype(np.uint8)
    boundary = np.zeros(labels.shape, bool)
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    boundary[1:, :] |= labels[1:, :] != labels[:-1, :]
    result[boundary] = (255, 230, 40)
    return result


def writePly(path, vertices, faces, colors=None, labels=None, binary=True):
    """Write a binary_little_endian (default) or ASCII 1.0 PLY mesh."""
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("PLY requires Nx3 vertices and Mx3 triangle indices")
    n = len(vertices)
    colors = np.full((n, 3), 180, np.uint8) if colors is None else np.asarray(colors, dtype=np.uint8)
    labels = np.zeros(n, np.int64) if labels is None else np.asarray(labels, dtype=np.int64)
    if colors.shape != (n, 3) or labels.shape != (n,) or not np.isfinite(vertices).all():
        raise ValueError("Invalid vertex attributes")
    if faces.size and (faces.min() < 0 or faces.max() >= n):
        raise ValueError("Face index outside vertex array")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        f"format {'binary_little_endian' if binary else 'ascii'} 1.0\n"
        "comment VisionMesh camera coordinates: x right y down z forward; metres\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property int label\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )

    if binary:
        vertex_dtype = np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
                ("label", "<i4"),
            ]
        )
        v_rec = np.empty(n, dtype=vertex_dtype)
        if n:
            v_rec["x"] = vertices[:, 0]
            v_rec["y"] = vertices[:, 1]
            v_rec["z"] = vertices[:, 2]
            v_rec["red"] = colors[:, 0]
            v_rec["green"] = colors[:, 1]
            v_rec["blue"] = colors[:, 2]
            v_rec["label"] = labels.astype("<i4")

        face_dtype = np.dtype([("count", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
        f_rec = np.empty(len(faces), dtype=face_dtype)
        if len(faces):
            f_rec["count"] = 3
            f_rec["i0"] = faces[:, 0].astype("<i4")
            f_rec["i1"] = faces[:, 1].astype("<i4")
            f_rec["i2"] = faces[:, 2].astype("<i4")

        with path.open("wb") as stream:
            stream.write(header.encode("ascii"))
            if n:
                v_rec.tofile(stream)
            if len(faces):
                f_rec.tofile(stream)
    else:
        with path.open("w", encoding="ascii", newline="\n") as stream:
            stream.write(header)
            for point, color, label in zip(vertices, colors, labels):
                stream.write(
                    f"{point[0]:.9g} {point[1]:.9g} {point[2]:.9g} "
                    f"{int(color[0])} {int(color[1])} {int(color[2])} {int(label)}\n"
                )
            for face in faces:
                stream.write(f"3 {int(face[0])} {int(face[1])} {int(face[2])}\n")
