# Verification record

## Naming revision — 29 September 2026

- Removed trailing underscores from project variables, parameters, and members.
- Converted project functions and native bindings to PascalCase; updated imports, callers, examples, documentation, and the console entry point.
- Configured pytest to discover the renamed `Test*` functions. Required Python protocols, PyTorch `forward`, language entry points, and external APIs retain their required spellings. The `doffs` property remains a data-style attribute.
- Rebuilt the C++ core and existing mesh/PLY test executable with GCC and C++23; all native checks passed.
- Compiled every Python source file for syntax validation and checked project imports statically.
- Python integration tests, pybind11 compilation, and Vulkan compilation/runtime were not rerun: this revision environment lacks PyTorch, OpenCV, pytest, pybind11, CMake, and Vulkan/GLFW development dependencies.
- The bundled datasets, checkpoint, and example results are unchanged.

## Original project verification (historical)

The following record was supplied with the original archive; it does not describe a fresh full-system run of this naming revision.

Verified on 28 September 2026 in a Linux x86-64 build environment. These are observed results, not estimates or guarantees about another machine.

## Executed checks

| Check | Observed result |
|---|---|
| CMake native build, GCC 13.3, C++23, Release | Core library, pybind11 extension and C++ test executable compiled and linked |
| C++ mesh/PLY checks | Passed: known tetrahedron area/volume/topology, open boundary, isolated vertex, degenerate/duplicate/nonmanifold cases, index rejection, PLY read |
| Python regression suite | **27 tests passed** |
| Synthetic camera calibration | Recovered intrinsics and stereo baseline within explicit numerical tolerances; rectification executed |
| Official OpenCV calibration photos | Downloaded 13 photos; detected 11 usable views, rejected 2; calibration RMS **0.2480 px** |
| Full generated experiment | 80 train / 16 validation / 16 test images, 16 epochs, best checkpoint chosen on validation |
| Held-out synthetic segmentation | Mean IoU **0.9841**; full confusion matrix and per-class scores in `examples/results/test_metrics.json` |
| Full synthetic stereo reconstruction | **10,761 vertices, 20,434 triangles**, no degenerate faces, duplicate faces, nonmanifold edges or winding conflicts |
| Synthetic disparity evaluation | Accepted-pixel MAE **0.1426 px**, coverage **69.68%**, bad-or-missing fraction **31.11%** at 2 px threshold |
| CPU zero-copy input | PyTorch and native float32 input addresses matched; mutations visible in the shared NumPy view |
| Native input checks | Wrong dtype, wrong shape, noncontiguous storage, unaligned data, nonfinite vertices and invalid indices rejected |
| Pretrained DeepLabV3-MobileNetV3 | Downloaded official weights and executed CPU inference; returned a 192 x 320 label map and 21 class names |
| GLSL shaders | Both compiled to SPIR-V with `glslc --target-env=vulkan1.1` |
| CMake Vulkan viewer build | Full viewer target, shader generation and adjacent shader copy succeeded |
| Vulkan execution | Ran 300 frames with Khronos validation on Mesa llvmpipe/LLVM 17; exit 0, no validation warnings/errors logged |
| Included quick-start config | Reconstructed and exported successfully using `configs/synthetic.json` and the bundled checkpoint |

An actual viewport screenshot is included at `examples/results/viewer.png`. This is rendered output from the implemented Vulkan viewer, not a generated mockup.

The synthetic segmentation score measures this deliberately simple generated distribution only. It does not establish performance on real data. The disparity acceptance filter removes difficult/occluded pixels, which is why coverage and bad-or-missing scores are included alongside accepted-pixel error. The synthetic reconstructed surface is open, not a watertight solid.

## Not verified here

- Windows/MSVC and Visual Studio 2026 execution: this environment is Linux. Windows presets, x64 setup and scripts are supplied, but no Windows executable is claimed to have been tested.
- A real Middlebury scene end to end: the official download server returned 502/timeouts. Its format adapter follows the official calibration/disparity specification and is covered by parser, unit, scaling, PFM and reconstruction tests. Real Middlebury accuracy is not claimed.
- Discrete GPU performance, CUDA training, arbitrary camera rigs, or all window-manager/minimize/resize combinations. Vulkan runtime checks used a software GPU on a private X11 test display.
- Hosted CI execution: the included GitHub Actions workflow has not been submitted to a repository.

## Reproduce on Windows

```powershell
.\.venv\Scripts\ctest.exe --preset windows-release
.\.venv\Scripts\python.exe -m visionmesh demo --epochs 16
.\out\build\windows-release\bin\visionmesh_viewer.exe runs/demo/reconstruction/mesh.ply --validation --frames 300
```

Run without `--frames` for normal interactive use. Predictions and timings can vary with hardware and supported library builds. The exact example reports, training history, mesh and overlay images are included for comparison.
