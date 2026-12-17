# VisionMesh

Calibrated stereo reconstruction, PyTorch image segmentation, zero-copy CPU tensor input to C++23 mesh processing, and a Vulkan desktop inspection viewer.

See [ROADMAP.md](ROADMAP.md) for the multi-phase plan toward industrial 3D metrology, multi-view TSDF reconstruction, mesh repair, and live sensor ingestion, and [CONTINUATION.md](CONTINUATION.md) for current build and benchmark status.

**Windows quick start:** See [START_HERE_WINDOWS.md](START_HERE_WINDOWS.md).

## What is implemented (Phase 1)

| Part | Implementation |
|---|---|
| Camera calibration | Monocular and paired stereo chessboards; intrinsics, distortion, extrinsics, rectification, per-view reprojection errors |
| OpenCV processing | Local contrast enhancement, ORB features, mutual ratio matching, calibrated epipolar filtering, sparse triangulation |
| Dense reconstruction | StereoSGBM, reverse matching consistency checks, metric depth including principal-point offset, filtered image-grid triangulation |
| PyTorch training & inference | Tiny U-Net synthetic training/validation/test splits plus pretrained DeepLabV3-MobileNetV3 inference |
| Native C++23 mesh core | Flat-array topology and geometry analysis (`analyze`, `segmentationEdges`): area, signed volume, AABB, area-weighted normals, duplicate/degenerate faces, edge incidence, connected components, winding conflicts, boundary and label-crossing edges |
| Binary PLY & STL I/O | C++ `binary_little_endian 1.0` and `ascii 1.0` PLY reader/writer (`readPly`, `writePly`), Binary/ASCII STL reader with vertex welding (`readStl`), unified `readMesh`, and vectorized NumPy binary PLY writer |
| Python/C++ bridge | pybind11 borrows contiguous CPU float32 vertices and int64 indices/labels through shared NumPy views without LibTorch ABI coupling |
| Vulkan viewport | Opens `.ply` (binary/ASCII) and `.stl` meshes; RGB/semantic colors, depth-tested triangles, point clouds, mesh boundaries, label crossings, wire edges, orbit/pan/zoom, resize and reload |

## Fast path after setup

```powershell
# Reconstruct using the included trained synthetic model and stereo pair
.\.venv\Scripts\python.exe -m visionmesh reconstruct --config configs/synthetic.json
.\out\build\windows-release\bin\visionmesh_viewer.exe runs/synthetic/mesh.ply

# Run C++ unit tests, 250k-triangle benchmark, and Python tests
ctest --preset windows-release
.\out\build\windows-release\vm_core_bench.exe
.\.venv\Scripts\python.exe -m visionmesh doctor
.\.venv\Scripts\python.exe examples/zero_copy.py
```

## Naming convention

- Types, structs, classes, enums: `CamelCase` (`MeshView`, `Analysis`, `StereoCamera`)
- Functions and methods: `camelCase` (`analyze`, `readMesh`, `writePly`, `segmentationEdges`)
- Variables, fields, parameters: `snake_case` (`bounds_min`, `vertex_count`, `area_epsilon`)

## License

Project code and generated samples: MIT. Third-party libraries and downloaded datasets/models retain their own terms; see [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
