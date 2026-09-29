# Data downloads

## Included synthetic data

`sample_data/stereo/` already contains a stereo pair, metric camera calibration, true disparity, and semantic mask. `sample_data/tiny_shapes.pt` is the model trained by this project's own code. No external dataset is required for `configs/synthetic.json`.

Recreate all generated training data with:

```powershell
.\.venv\Scripts\python.exe -m visionmesh generate --output data/synthetic
```

The four synthetic labels are background, rectangle, circle, and triangle. Colors correlate with shape classes deliberately so the small CPU model can demonstrate the full pipeline. This is not a benchmark for general shape understanding or real scenes.

## Middlebury: real stereo reconstruction

Official dataset and evaluation page:

https://vision.middlebury.edu/stereo/submit3/

Direct ZIP downloads used by this project:

- Images and calibration at quarter resolution, about 30 MB: https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-data-Q.zip
- Left-view ground truth: https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-GT0-Q.zip

Automated command:

```powershell
.\.venv\Scripts\python.exe -m visionmesh download middlebury --output data/middlebury --scene Motorcycle
```

Manual download: extract both archives. Locate `MiddEval3/trainingQ/Motorcycle` (some extractors omit the outer `MiddEval3` directory). Copy these files into `data/middlebury/Motorcycle`:

| File | Use |
|---|---|
| `im0.png` | Left image |
| `im1.png` | Right image |
| `calib.txt` | Calibration at this image resolution |
| `disp0GT.pfm` | Left ground-truth disparity for evaluation |
| `mask0nocc.png` | Optional official non-occluded mask; retained by downloader, not used by the simple project metrics |

Then run `python -m visionmesh reconstruct --config configs/middlebury.json` with the project Python interpreter.

**Server availability:** Middlebury returned HTTP 502/timeouts from the build environment. The URLs and file conventions were verified against the official documentation, but downloading and processing this external scene could not be completed there. A local synthetic stereo pair is included to make initial setup independent of that server. The downloader retries and reports failures rather than substituting unrelated data.

For other scenes, pass `--scene Adirondack` (or another listed training scene) and edit the three image/calibration paths and ground-truth path in a copy of the config. Config paths are relative to the JSON file, not the terminal directory.

For full-resolution data:

- Overview and calibration format: https://vision.middlebury.edu/stereo/data/scenes2014/
- Motorcycle, perfectly rectified variant: https://vision.middlebury.edu/stereo/data/scenes2014/datasets/Motorcycle-perfect/
- Per-scene archives: https://vision.middlebury.edu/stereo/data/scenes2014/zip/

Download `im0.png`, `im1.png`, `calib.txt`, and optionally `disp0.pfm`. Change `ground_truth` to the full-resolution `disp0.pfm`. Do not mix a quarter-resolution calibration file with full-resolution images. The project scales images, focal length, principal points, disparity range and evaluation disparities together. Prefer the `perfect` version for the horizontal stereo matcher.

The project's metrics are transparent diagnostics, **not an official Middlebury leaderboard evaluation**. They report error on accepted finite, positive reference disparities, valid coverage, and a bad-or-missing fraction. They do not reproduce the benchmark's full occlusion-mask, integer-disparity and ranking protocol. `mask0nocc.png` is not applied. At resized resolutions the pixel-error threshold applies in processed-image pixels.

## OpenCV: real calibration images

Official camera calibration tutorial:

https://docs.opencv.org/4.12.0/dc/dbb/tutorial_py_calibration.html

Official sample folder:

https://github.com/opencv/opencv/tree/4.12.0/samples/data

```powershell
.\.venv\Scripts\python.exe -m visionmesh download calibration --output data/calibration
.\.venv\Scripts\python.exe -m visionmesh calibrate --left "data/calibration/left*.jpg" --board 9 6 --square-m 0.025 --output runs/calibration.json
```

These are 9 x 6 **inner corners**, not 9 x 6 squares. `0.025` metres is an illustrative square size for these examples, not a verified physical measurement of the photographed sample board. With your own camera, use your board's measured square size. The sample calibration belongs to its original camera and must never be reused for your camera or the Middlebury pair.

## Semantic training on real data

Middlebury's `disp0GT.pfm` is a disparity target, not a semantic mask. The ready-made real-image path uses the official pretrained DeepLabV3-MobileNetV3 weights with 20 Pascal VOC object classes plus background. The weight URL, architecture and categories come from Torchvision:

https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.segmentation.deeplabv3_mobilenet_v3_large.html

For your own model, label images as single-channel PNG masks and use [CUSTOM_DATA.md](CUSTOM_DATA.md). The fully automated external-data adapter in this release is Middlebury stereo.

External datasets and pretrained weights are not bundled in this ZIP. Follow their attribution and use terms when publishing experiments or redistributing data.
