# VisionMesh Continuation Log

## Current State: Phase 1 Complete

### Completed in Phase 1
- **Repo Hygiene**: Removed committed `python/visionmesh/_native.cp314-win_amd64.pyd`, `python/visionmesh.egg-info/`, and `runs/` directory; updated `.gitignore`.
- **Build Flexibility**: Updated `CMakeLists.txt` (`find_package(Python 3.10 ...)`, `pybind11 2.13+`, added `cpp/src/stl.cpp` and `vm_core_bench` target) and `pyproject.toml` (`requires-python = ">=3.10"`).
- **Naming Standardization**: Standardized C++ core (`mesh.hpp`, `mesh.cpp`, `ply.cpp`, `stl.cpp`, `bindings.cpp`), viewer calls (`viewer/renderer.cpp`), Python I/O (`io.py`), native bridge (`native.py`), CLI entry point (`cli.py:main`), and tests to `camelCase` functions (`CamelCase` types, `snake_case` variables).
- **Flat-Array Topology Core (`cpp/src/mesh.cpp`)**: Replaced `std::map` and `std::set` with pre-reserved flat `std::vector` + `std::sort` + linear scans for edge incidence, duplicate face detection, and segmentation label crossings.
- **Binary PLY & STL Support**:
  - `cpp/src/ply.cpp`: Added `binary_little_endian 1.0` reader and writer (`writePly`) alongside `ascii 1.0`.
  - `cpp/src/stl.cpp`: Added Binary and ASCII STL reader (`readStl`) with bit-exact vertex welding into indexed manifold meshes.
  - `cpp/src/mesh.cpp`: Added `readMesh()` extension dispatcher (`.ply` / `.stl`).
  - `python/visionmesh/io.py`: Upgraded `writePly(..., binary=True)` to vectorized NumPy structured-array binary output.

### Verified Locally (Linux GCC 12.2, `-std=c++2b -O3 -Wall -Wextra -Wpedantic`, Python 3.11 + NumPy 2.1)
- `vm_core_tests`: **Passed** (0 compiler warnings) — tetrahedron invariants, open boundary, isolated vertex, degenerate/duplicate/non-manifold/winding checks, ASCII PLY, Binary PLY round-trip, Binary STL cube welding (8 vertices, 12 faces, area=6.0, volume=1.0, closed manifold), ASCII STL.
- `vm_core_bench` (125,751 vertices, 250,000 triangles):
  - Legacy `std::map`/`std::set` topology pass alone: `148.49 ms`
  - New flat-array full `vm::analyze`: `74.42 ms` (`2.00x` faster than legacy topology pass alone)
  - C++ Binary PLY: `write = 16.12 ms`, `read = 7.39 ms`, `size = 5.38 MB`
  - C++ ASCII PLY: `write = 116.22 ms`, `read = 224.89 ms`, `size = 8.65 MB` (`30.4x` faster read, `7.2x` faster write, `38%` smaller)
- Python vectorized `writePly` (250k triangles): `8.34 ms`, verified bit-identically by C++ `vm::readMesh` + `vm::analyze`.
- `py_compile`: Passed across all `.py` files in `python/visionmesh/`, `tests/`, and `examples/`.

### Pending Verification on Windows 11 (Visual Studio 2026 + Vulkan 1.4 SDK + PyTorch venv)
- Full CMake build (`_native` pybind11 module + `visionmesh_viewer.exe` + `vm_core_tests` + `vm_core_bench`).
- Full `pytest` suite (`tests/test_native.py`, `test_stereo.py`, `test_calibration.py`, `test_learning_pipeline.py`).

## Next Step: Phase 2
1. Add `python/visionmesh/stereo_onnx.py` with ONNX Runtime learned stereo inference (with automatic CPU/CUDA provider selection and SGBM fallback).
2. Upgrade `python/visionmesh/learning.py` to support instance segmentation returning `(instance_ids, class_ids, scores)`.
3. Implement C++ 3D-aware label refinement in `vm_core` and expose via `bindings.cpp`.
