# VisionMesh

A complete source project for calibrated stereo reconstruction, PyTorch image segmentation, zero-copy CPU tensor input to C++ mesh analysis, and a Vulkan desktop inspection viewer.

**Start with [START_HERE_WINDOWS.md](START_HERE_WINDOWS.md). Extract the folder and open it in Visual Studio; you do not need to create another CMake template.**

## What is implemented

| Part | Implementation |
|---|---|
| Camera calibration | Monocular and paired stereo chessboards; intrinsics, distortion, extrinsics, rectification, per-view reprojection errors |
| OpenCV processing | Local contrast enhancement, ORB features, mutual ratio matching, calibrated epipolar filtering, sparse triangulation |
| Dense reconstruction | StereoSGBM, reverse matching consistency checks, metric depth including principal-point offset, filtered image-grid triangulation |
| PyTorch training | Tiny U-Net, generated training/validation/test splits, deterministic seed, best validation checkpoint, independent test evaluation |
| Real-image inference | Torchvision DeepLabV3 with MobileNetV3; official pretrained COCO/VOC weights downloaded on first use |
| Native mesh processing | C++23 area, AABB, area-weighted normals, duplicate/degenerate triangles, edge incidence, connected components, winding conflicts, boundary and label-crossing edges |
| Python/C++ bridge | pybind11 borrows contiguous CPU float32 vertices and int64 indices/labels through shared NumPy views; no LibTorch ABI dependency |
| Vulkan viewport | RGB/semantic colors, depth-tested triangles, point clouds, mesh boundaries, label crossings, wire edges, orbit/pan/zoom, resize and reload |
| Reproducible outputs | PLY, NPZ arrays, overlays, feature matches, metric reports, effective calibration, source hashes and version information |

## Fast path after setup

```powershell
# Uses the included trained synthetic model and stereo pair; no dataset download.
.\.venv\Scripts\python.exe -m visionmesh reconstruct --config configs/synthetic.json
.\out\build\windows-release\bin\visionmesh_viewer.exe runs/synthetic/mesh.ply

# Recreate the synthetic dataset, train from scratch, test, and run everything.
powershell -File scripts/run_demo.ps1
```

The CPU pipeline does not require CUDA. The viewer requires a Vulkan-capable graphics driver. Install a current **Vulkan 1.4 SDK**; the renderer uses the Vulkan 1.1 core subset for wider hardware compatibility. It does not depend on a Vulkan 1.4-only feature.

## Example output

![Actual Vulkan viewport](examples/results/viewer.png)

The image above is the shipped synthetic reconstruction rendered with predicted labels and boundary overlays. Press `1` to inspect original RGB colors.

## Project map

| Path | Purpose |
|---|---|
| `CMakeLists.txt`, `CMakePresets.json` | Native build, dependency discovery, Visual Studio presets, CTest |
| `cpp/include/visionmesh/mesh.hpp` | Public mesh types and borrowed views |
| `cpp/src/mesh.cpp` | Topology and geometric algorithms |
| `cpp/src/bindings.cpp` | Strict pybind11 interface and GIL handling |
| `cpp/src/ply.cpp` | ASCII PLY triangle/point-cloud reader |
| `viewer/` | Windowing, Vulkan resource lifecycle, camera math, GLSL shaders |
| `python/visionmesh/` | Calibration, datasets, stereo, ML, I/O, native bridge, CLI |
| `configs/` | Included synthetic, Middlebury, and custom stereo configurations |
| `scripts/` | Windows and Linux installation/build/demo commands |
| `tests/`, `cpp/tests/` | Numerical, topology, interop and end-to-end regression checks |
| `sample_data/` | Generated stereo pair, ground truth, calibration and trained TinyUNet checkpoint |
| `examples/results/` | Actual generated mesh, images, metrics and training history |
| `docs/` | Dataset links, architecture, replacement data, limitations, troubleshooting and verification |

## Public dataset

Use [Middlebury Stereo Evaluation v3](https://vision.middlebury.edu/stereo/submit3/) at quarter resolution:

```powershell
.\.venv\Scripts\python.exe -m visionmesh download middlebury --output data/middlebury --scene Motorcycle
.\.venv\Scripts\python.exe -m visionmesh reconstruct --config configs/middlebury.json
.\out\build\windows-release\bin\visionmesh_viewer.exe runs/middlebury/mesh.ply
```

The downloader retrieves the official image/calibration ZIP and ground-truth ZIP and extracts the requested scene. See [docs/DATASETS.md](docs/DATASETS.md) for direct URLs and manual installation. If that university server is unavailable, the included synthetic path still runs. Internet access is also needed for the first pretrained-model download (about 42 MB).

Middlebury provides stereo disparity ground truth, **not semantic segmentation labels**. Its images run through pretrained segmentation; train on your own semantic masks using the manifest format in [docs/CUSTOM_DATA.md](docs/CUSTOM_DATA.md).

## Viewport controls

| Input | Action |
|---|---|
| Left mouse drag | Orbit |
| Right mouse drag | Pan |
| Mouse wheel | Zoom |
| `1` / `2` | Image colors / predicted semantic colors |
| `B` | Toggle cyan open-mesh boundary edges |
| `S` | Toggle yellow edges joining differently labeled vertices |
| `W` | Toggle triangle wire edges |
| `P` | Toggle point cloud |
| `R` | Reload the same PLY after another inference run |
| `Home` | Reset camera |
| `Esc` | Close |

The 3D view shows inference results projected onto geometry. `overlay.png` shows pixel-level segmentation contours on the source image. This release processes still stereo pairs; it is not a live camera/video application.

## Test and inspect

```powershell
.\.venv\Scripts\ctest.exe --preset windows-release
.\.venv\Scripts\python.exe -m visionmesh doctor
.\.venv\Scripts\python.exe examples/zero_copy.py
.\out\build\windows-release\bin\visionmesh_viewer.exe examples/results/mesh.ply --validation
```

Read [docs/VERIFICATION.md](docs/VERIFICATION.md) for what was actually executed, including platform limitations. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for mathematical conventions and the exact zero-copy contract. Windows binaries are intentionally built on your machine.

## Scope

This is an implemented, runnable reference project. Dense reconstruction is calibrated stereo surface reconstruction from a pair, not general multi-view SfM, SLAM, Poisson meshing, or a watertight CAD solid reconstructor. The synthetic model is a learning demonstration; real-image semantic quality depends on the pretrained categories or your labeled training data. Edge topology checks do not certify freedom from self-intersections or all vertex-manifold defects.

C++ targets C++23. Standard headers are used instead of `import std;` so the same source builds with the pinned pybind11 integration and GCC/MSVC without experimental standard-library module configuration.

Project code and generated samples: MIT. Third-party libraries and downloaded datasets/models retain their own terms; see [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).

## Code naming

Variables, parameters, and members use names such as `bounds_min`, `mesh`, and `stats`, without trailing underscores. Project-defined functions use PascalCase, such as `Analyze`, `CreateSwapchain`, and `LoadCamera`. Required language/framework names and external APIs retain their compatible spellings. See `docs/VERIFICATION.md` for checks performed on this revision.
