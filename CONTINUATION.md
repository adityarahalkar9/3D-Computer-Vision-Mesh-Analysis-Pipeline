# VisionMesh Continuation Log

## Current State: Phase 2 Complete

### Completed in Phase 1 (Verified on Windows 11 x64 MSVC 19.52 + Vulkan 1.4.357 + Python 3.15.2)
- Repo hygiene, `camelCase` API standardization, flat-array `vm::analyze` (86.57 ms vs. 272.36 ms legacy on 250k triangles = 3.15x speedup), Binary PLY (7.48 ms write / 22.87 ms read vs. 703 ms / 876 ms ASCII), Binary & ASCII STL reader with vertex welding.
- Windows 11 CTest gate: 2/2 suites passed (37/37 targets built cleanly on x64).

### Completed in Phase 2
- **C++23 3D-Aware Label Refinement & Instance Splitting (`cpp/include/visionmesh/refine.hpp`, `cpp/src/refine.cpp`, `cpp/src/bindings.cpp`)**:
  - `vm::refineLabels3d`: Builds a CSR mesh adjacency graph pruned by relative depth jumps and optional max edge length, runs iterative 3D neighborhood majority voting, and absorbs tiny isolated label islands without bleeding across depth discontinuities.
  - `vm::splitInstances3d`: Separates physically disconnected 3D mesh components sharing a semantic class into unique 3D `instance_id`s with configurable minimum vertex filtering.
  - Zero-copy CPU tensor bindings exposed via `_native.refineLabels3d` and `_native.splitInstances3d` with GIL release.
- **Pluggable ONNX Runtime Learned Stereo (`python/visionmesh/stereo_onnx.py`)**:
  - `OnnxStereoMatcher` and `computeOnnxDisparity` supporting RAFT/IGEV/CREStereo/MobileStereoNet-style ONNX models with automatic `pad_divisor` padding, `imagenet`/`unit`/`raw` normalization, optional flip-based L-R consistency checking, and CUDA/CPU execution provider selection.
- **Instance Segmentation Upgrade (`python/visionmesh/learning.py`)**:
  - Added `SegmentationResult` dataclass (`class_labels`, `instance_labels`, `confidence`, `classes`, `instances`) and `inferInstance()`.
  - Added `instance_pretrained` mode using Torchvision `MaskRCNN_ResNet50_FPN_V2` (80 COCO classes, true per-instance masks/scores/boxes) and 2D connected-component instance extraction for semantic models (`tiny` / `pretrained`).
- **Pipeline Integration (`python/visionmesh/pipeline.py`, `configs/instance_inspection.json`)**:
  - Wired `stereo_backend` (`sgbm`/`onnx`), `inferInstance()`, `refineLabels3d()`, and `splitInstances3d()` into `RunConfig`, saving `instance_ids` and `raw_labels` in `reconstruction.npz` and reporting refinement & instance stats in `report.json`.
- **Build Fix (`CMakeLists.txt`)**: Fixed `find_package(pybind11 CONFIG REQUIRED ...)` permanently (compatible with `pybind11 3.1.0`).

### Next Step: Phase 3
1. Implement spatial-hashed TSDF voxel volume + Marching Cubes in C++ (`cpp/src/tsdf.cpp`) with running weighted RGB and instance-label fusion.
2. Implement C++ geometry repair operators (`cpp/src/repair.cpp`): statistical outlier removal, Taubin smoothing, small-hole filling, non-manifold/winding repair, and QEM decimation.
