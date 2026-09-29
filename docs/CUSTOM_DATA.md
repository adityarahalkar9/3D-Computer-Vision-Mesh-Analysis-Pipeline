# Replace the dataset

## Image segmentation training

Create RGB images and same-size single-channel PNG masks. Mask pixel values are class IDs `0..C-1`; use `255` to ignore a pixel. RGB-colored annotation images must be converted to class IDs first. Do not pass disparity/depth images as semantic masks.

Save `data/my_dataset/manifest.json` with paths relative to that manifest:

```json
{
  "classes": ["background", "part", "defect"],
  "samples": [
    {"image": "images/part01.png", "mask": "masks/part01.png", "split": "train"},
    {"image": "images/part02.png", "mask": "masks/part02.png", "split": "val"},
    {"image": "images/part03.png", "mask": "masks/part03.png", "split": "test"}
  ]
}
```

This three-record example documents the format; a useful model needs many representative labeled images. Split by scene, capture sequence, part or subject so nearly identical images do not leak between sets. Keep class order identical when resuming evaluation or inference.

```powershell
.\.venv\Scripts\python.exe -m visionmesh train --manifest data/my_dataset/manifest.json --output runs/my_model --epochs 30 --batch-size 8 --size 192 256
.\.venv\Scripts\python.exe -m visionmesh evaluate --manifest data/my_dataset/manifest.json --checkpoint runs/my_model/best.pt --split test --output runs/my_model/test.json
```

`--size` is height then width. Training resizes images and masks; class masks use nearest-neighbor interpolation. The model contains no fixed image-size assumption; inference upsamples logits to the exact processed stereo-image dimensions before choosing classes.

To project your model's results onto a stereo mesh, set:

```json
"segmentation": "tiny",
"checkpoint": "../runs/my_model/best.pt"
```

inside a reconstruction config in `configs/`. Class names are saved in the checkpoint and copied into `report.json`; the viewer uses a deterministic label palette.

## Your own stereo cameras

Use synchronized left/right images of a static scene from a fixed horizontal rig. Capture 15–25 paired checkerboard views with varying position, tilt and distance, with the full board visible in both cameras. Keep resolution and focus fixed. Measure a square edge in metres.

Place captures in `data/my_capture/calibration/left/` and `right/` with matching sortable filenames, for example `001.png`, `002.png`. Pairing is by sorted filename order; the tool cannot determine whether two photos were synchronized.

```powershell
.\.venv\Scripts\python.exe -m visionmesh calibrate --left "data/my_capture/calibration/left/*.png" --right "data/my_capture/calibration/right/*.png" --board 9 6 --square-m 0.025 --output data/my_capture/stereo_calibration.json
```

Review `rms_px`, `stereo_rms_px`, rejected images, and per-view reprojection errors. Badly blurred, poorly distributed or incorrectly paired captures cannot be fixed by a low scalar error alone. Sample square sizes must be replaced with your measured physical value.

Place a new scene's unrectified captures at `data/my_capture/left.png` and `right.png`, then run:

```powershell
.\.venv\Scripts\python.exe -m visionmesh reconstruct --config configs/custom_stereo.json
```

The config's `rectify: true` remaps raw captures using the stereo-calibration JSON. A mono calibration alone cannot recover a metric baseline. A pair of arbitrary internet photographs is not sufficient input for this calibrated stereo path.

## Already rectified cameras

Provide `camera.json` using this schema and set `rectify: false` or omit it:

```json
{
  "fx": 700.0,
  "fy": 700.0,
  "cx": 319.5,
  "cy": 239.5,
  "cx_right": 319.5,
  "baseline_m": 0.12,
  "width": 640,
  "height": 480,
  "ndisp": 128
}
```

Replace every example number with the correct calibration. The right camera must be physically to the right of the left camera, share the rectified focal lengths and vertical principal point, and use horizontal epipolar lines.

## Configuration reference

| Key | Meaning |
|---|---|
| `left`, `right`, `calibration`, `output` | Required paths relative to the config |
| `rectify` | Raw stereo-calibration JSON remapping; default false |
| `segmentation` | `none`, `tiny`, or `pretrained` |
| `checkpoint` | Required only for `tiny` |
| `device` | `cpu` by default; optional `cuda` needs a separately installed compatible GPU PyTorch build |
| `max_width` | Maximum processed width, default 960 |
| `num_disparities` | SGBM search width in processed pixels, positive multiple of 16; by default derives from calibration |
| `min_disparity` | Start of disparity search, default 0 |
| `block_size` | Odd SGBM block size >=3, default 5 |
| `lr_threshold` | Left/right consistency tolerance in processed pixels, default 1.5 |
| `mesh_stride` | Image-grid sampling interval, default 3 |
| `max_relative_depth_jump` | Reject triangle when depth range exceeds this fraction of its minimum depth, default .08 |
| `max_depth_m` | Reject points deeper than this distance, default 30 |
| `ground_truth` | Optional rectified original-resolution `.npy` or grayscale PFM disparity; evaluation only |

For a geometry-only run choose `none`; class labels are zero and no trained model is loaded. For thin details reduce `mesh_stride` at the cost of more memory and triangles. Low-texture, transparent, reflective and occluded surfaces can produce gaps or wrong correspondences; inspect coverage as well as accepted-point error.
