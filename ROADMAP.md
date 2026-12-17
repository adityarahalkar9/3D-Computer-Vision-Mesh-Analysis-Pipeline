# VisionMesh Roadmap

This roadmap tracks the evolution of VisionMesh from a single-pair calibrated stereo reference pipeline into a unified 3D perception, geometry repair, metrology, and Vulkan inspection platform.

## Architecture

```text
[ Live Stereo / RGB-D / Video / Still Pairs ]              (Phase 6)
                      |
                      v
[ Learned Stereo (ONNX) + Instance Segmentation ]          (Phase 2)
                      |
                      v
[ Spatial-Hashed TSDF Fusion + Marching Cubes (C++23) ]    (Phase 3)
                      |
                      v
[ C++23 Geometry Processing & Repair (vm_core) ]           (Phases 1 & 3)
                      |
                      v
[ C++23 Metrology, ICP, CAD Deviation & Grasp Engine ]     (Phase 4)
                      |
                      v
[ Vulkan 1.4 Inspection Viewport (DEVICE_LOCAL + Live) ]   (Phase 5)
```

## Phases

### Phase 1 — Repo Hygiene, High-Throughput C++ Core & Binary I/O (Completed)
- Remove committed build/run artifacts (`_native.*.pyd`, `*.egg-info`, `runs/`).
- Loosen Python requirement to `>=3.10` in `CMakeLists.txt` and `pyproject.toml`.
- Standardize public C++ and Python bridge/IO functions to `camelCase` (`CamelCase` types, `snake_case` variables).
- Replace `std::map`/`std::set` topology passes in `cpp/src/mesh.cpp` with flat sorted arrays.
- Add `binary_little_endian 1.0` PLY reading/writing in C++ and vectorized NumPy binary PLY writing in Python.
- Add Binary & ASCII STL reader with deterministic vertex welding (`cpp/src/stl.cpp`) and `readMesh()` format dispatch.
- Add 250k-triangle benchmark (`cpp/tests/bench_mesh.cpp`).

### Phase 2 — Real-World Perception (Learned Stereo + Instance Segmentation)
- Add pluggable ONNX Runtime learned stereo backend (e.g., RAFT-Stereo / IGEV-Stereo quantized/FP16) alongside StereoSGBM.
- Upgrade segmentation to per-instance segmentation (`instance_id`, `class_id`, `confidence`).
- Add C++ 3D-aware label refinement using depth discontinuities and connected-component majority voting.

### Phase 3 — Multi-View TSDF Fusion & C++ Geometry Repair
- Implement spatial-hashed TSDF voxel volume + Marching Cubes in C++ (`cpp/src/tsdf.cpp`) with color and instance-label integration.
- Implement C++ repair operators (`cpp/src/repair.cpp`): statistical outlier removal, Taubin/bilateral smoothing, small-hole filling, non-manifold/winding repair, and QEM decimation.

### Phase 4 — 3D Metrology, CAD-to-Scan Deviation & Grasp Analysis
- Per-instance PCA Oriented Bounding Box (L x W x H in mm), enclosed volume, centroid, and plane-fit flatness residuals (`cpp/src/metrology.cpp`).
- Coarse-to-fine Point-to-Plane ICP against a golden STL/PLY reference (`cpp/src/icp.cpp`) and signed point-to-mesh deviation with Pass/Fail tolerance reports (`cpp/src/deviation.cpp`).
- Antipodal / planar grasp patch extraction and approach clearance analysis (`cpp/src/grasp.cpp`).

### Phase 5 — Vulkan 1.4 Inspection Viewport Upgrade
- Target `VK_API_VERSION_1_4` and `--target-env=vulkan1.4`.
- Migrate mesh buffers to staging-buffer -> `DEVICE_LOCAL` GPU memory.
- Add Render Mode `3` (signed deviation heatmap clamped to tolerance) and Mode `4` (instance IDs + OBB wireframes + grasp arrows).
- Add low-latency binary/shared-memory live reload.

### Phase 6 — Live Sensor Ingestion & Turnkey Workflows
- Unified capture backend supporting calibrated USB stereo cameras, RGB-D sensors (RealSense / OAK-D), and recorded replay streams.
- Turnkey CLI commands: `visionmesh inspect`, `visionmesh scan`, and `visionmesh measure`.
