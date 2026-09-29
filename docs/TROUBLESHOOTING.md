# Troubleshooting

| Symptom | Action |
|---|---|
| `py -3.12` not found | Install the 64-bit Python 3.12 interpreter and Windows `py` launcher. Check `py -0p`. |
| CMake cannot find the compiler | Use the setup script or x64 Developer PowerShell for Visual Studio. Install the C++ desktop workload. |
| CMake cannot find Vulkan/glslc | Install the Vulkan SDK with shader tools, reopen the shell, and check `$env:VULKAN_SDK`. A GPU driver alone is insufficient for compilation. |
| GLFW download fails | Check access to GitHub; configure again. Alternatively install GLFW and provide its CMake package with `CMAKE_PREFIX_PATH`. Source version and archive hash are pinned. |
| `_native` missing | Build `_native` through CMake. Confirm `python/visionmesh/_native*.pyd` exists and run with this project's `.venv` Python. |
| DLL load failed / wrong architecture | Use x64 Python with x64 native build. Rebuild after changing Python/compiler. Ensure the Visual C++ runtime supplied with Visual Studio is installed. |
| Module built but Python imports another package | Run `.\.venv\Scripts\python.exe -m pip install --no-deps -e .` in the project root. Check `visionmesh.__file__`. |
| Debug Python library requested | Use `windows-release`. Release Python wheels are intentionally paired with a Release native extension. |
| Shader file missing | Build `visionmesh_viewer`; CMake copies the compiled shaders beside the executable. Keep the `shaders` directory with it. |
| Viewer fails to initialize Vulkan | Update your GPU driver. On hybrid laptops select the discrete GPU if needed. Check `vulkaninfo` from the SDK. Virtual machines need Vulkan support. |
| Validation layer missing | Install validation layers with the SDK, or run without `--validation`. |
| No reconstructed vertices | Check left/right ordering, exact calibration dimensions, baseline units, texture, disparity search range, and depth limit. |
| Holes or missing foreground | Inspect the disparity image. Occlusions/reflective regions are expected to be rejected; do not use ground truth as input to hide failures. |
| Poor synthetic labels after one epoch | Run the default 16-epoch demo, or use the included trained sample checkpoint. |
| Real scene gets mostly background | The pretrained model only recognizes its VOC classes. Train a model on your actual target categories. |
| University server returns 502/timeouts | Use the included data and retry the official manual download later. Keep calibration/images at the same resolution. |
| File in use when rebuilding `.pyd` | Stop Python processes that imported the extension before rebuilding on Windows. |
| `build.ninja` repeatedly dirty | Check Windows time/date and file timestamps, avoid sync folders, then remove only this project's `out/build/windows-release` directory and reconfigure. |
| PowerShell script policy blocks execution | Use the documented manual commands in Developer PowerShell; do not change organization-wide policy. |

## Linux

Use Python 3.12, GCC 13+ (or a compatible C++23 compiler), Vulkan headers/loader and `glslc`. GLFW's X11 source build also needs the usual X11 development packages. On Ubuntu 24.04, install `build-essential python3.12-venv python3.12-dev libvulkan-dev glslc libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev`, plus a Vulkan-capable driver. Then run:

```bash
bash scripts/setup_linux.sh
.venv/bin/python -m visionmesh reconstruct --config configs/synthetic.json
out/build/linux-release/bin/visionmesh_viewer runs/synthetic/mesh.ply
```

For a server without a desktop/display or Vulkan development packages:

```bash
bash scripts/setup_linux.sh linux-headless
.venv/bin/python -m visionmesh demo
```

macOS is not configured: a Vulkan portability/MoltenVK path would require additional instance/device extension handling.

## Rebuild only native code

```powershell
.\.venv\Scripts\cmake.exe --build --preset windows-release --target _native vm_core_tests visionmesh_viewer
.\.venv\Scripts\python.exe -m pytest tests -q
```

Python edits are picked up by the editable installation; C++ edits require rebuilding. Press `R` in the viewer after another pipeline run finishes writing the same PLY. Do not reload a partially written output.
