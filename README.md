# VisionMesh

Calibrated stereo reconstruction, PyTorch instance/semantic segmentation, zero-copy CPU tensor input to C++23 mesh processing, and a Vulkan desktop inspection viewer.

See [ROADMAP.md](ROADMAP.md) for the 6-phase architecture plan and [CONTINUATION.md](CONTINUATION.md) for current build and benchmark status.

**Windows quick start:** See [START_HERE_WINDOWS.md](START_HERE_WINDOWS.md).

## What is implemented (Phases 1–2)

| Part | Implementation |
|---|---|
| Camera calibration | Monocular and paired stereo chessboards; intrinsics, distortion, extrinsics, rectification, per-view reprojection errors |
| Dense stereo | Classical `StereoSGBM` (3-way + L-R check) plus pluggable ONNX Runtime learned stereo backend (`stereo_onnx.py`) with auto-padding and optional L-R verification |
| Segmentation | `TinyUNet` training/inference, pretrained `DeepLabV3-MobileNetV3`, and pretrained `MaskRCNN-ResNet50-FPN-V2` instance segmentation (`instance_pretrained`) returning aligned class, instance, and confidence maps |
| C++23 3D label refinement | `refineLabels3d` (depth-barrier majority voting + tiny-island absorption) and `splitInstances3d` (3D connected-component instance separation) |
| Native C++23 mesh core | Flat-array topology and geometry analysis (`analyze`, `segmentationEdges`): area, signed volume, AABB, area-weighted normals, duplicate/degenerate faces, edge incidence, connected components, winding conflicts, boundary and label-crossing edges |
| Binary PLY & STL I/O | C++ `binary_little_endian 1.0` and `ascii 1.0` PLY reader/writer (`readPly`, `writePly`), Binary/ASCII STL reader with vertex welding (`readStl`), unified `readMesh`, and vectorized NumPy binary PLY writer |
| Python/C++ bridge | pybind11 borrows contiguous CPU float32 vertices and int64 indices/labels through shared NumPy views without LibTorch ABI coupling |
| Vulkan viewport | Opens `.ply` (binary/ASCII) and `.stl` meshes; RGB/semantic colors, depth-tested triangles, point clouds, mesh boundaries, label crossings, wire edges, orbit/pan/zoom, resize and reload |

## Build & test (Windows x64)

```powershell
# In an x64 Visual Studio Developer PowerShell:
cmake --preset windows-release
cmake --build --preset windows-release --parallel
ctest --preset windows-release
.\out\build\windows-release\vm_core_bench.exe
```

## Naming convention

- Types, structs, classes, enums: `CamelCase` (`MeshView`, `Analysis`, `RefineConfig`)
- Functions and methods: `camelCase` (`analyze`, `readMesh`, `writePly`, `refineLabels3d`, `splitInstances3d`)
- Variables, fields, parameters: `snake_case` (`bounds_min`, `vertex_count`, `max_relative_depth_jump`)

## License

Project code and generated samples: MIT. Third-party libraries and downloaded datasets/models retain their own terms; see [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
