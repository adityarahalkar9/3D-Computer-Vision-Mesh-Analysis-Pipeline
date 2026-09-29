# Start here: Visual Studio 2026 on Windows x64

## 1. Install the required components once

Open **Visual Studio Installer → Modify → Desktop development with C++**. Include the x64/x86 C++ build tools, Windows SDK, and C++ CMake tools for Windows. You already have Visual Studio 2026; verify this workload is installed.

Install **64-bit Python 3.12**, including the `py` launcher:

- https://www.python.org/downloads/release/python-31210/ (Windows 64-bit installer)
- Later maintained Python 3.12 installations also work. The pinned project environment is Python 3.12, not 3.14.

Install **LunarG Vulkan SDK 1.4 for Windows**, with shader tools and validation layers:

- https://vulkan.lunarg.com/sdk/home#windows

Install/update your GPU vendor's Vulkan-capable graphics driver. The SDK supplies development tools; the graphics driver supplies the device implementation. Reopen PowerShell/Visual Studio after SDK installation so `VULKAN_SDK` is visible.

No separate C++ OpenCV, CUDA Toolkit, LibTorch, vcpkg, or manually installed pybind11 is required. OpenCV and PyTorch are Python wheels; the build discovers pybind11 in `.venv`. CMake downloads pinned GLFW 3.4 on the first viewer build.

## 2. Extract and run setup

Extract the ZIP so this file is at `C:\Dev\VisionMesh\START_HERE_WINDOWS.md`. Avoid nesting another `VisionMesh` folder inside a newly generated Visual Studio template. Keep the path short, writable, and outside OneDrive for your first build.

Open PowerShell in that folder:

```powershell
cd C:\Dev\VisionMesh
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
```

`-ExecutionPolicy Bypass` applies only to this PowerShell invocation. If organizational policy disallows local scripts, use the manual commands below instead.

The script selects the installed x64 Visual Studio toolchain, creates `.venv`, installs pinned CPU packages, configures CMake, builds the native extension/viewer, and runs tests. The first installation downloads several hundred MB and needs internet access.

**Do not run Python from a different environment.** Always use `.\.venv\Scripts\python.exe` from this project, as shown in the commands.

## 3. Run the included data immediately

```powershell
.\.venv\Scripts\python.exe -m visionmesh reconstruct --config configs/synthetic.json
.\out\build\windows-release\bin\visionmesh_viewer.exe runs/synthetic/mesh.ply
```

You should see a textured depth scene containing a rectangle, circle, and triangle. Press `1` for RGB, `2` for model labels, and drag the left mouse button to see its depth layers. Results are in `runs\synthetic`: mesh, overlays, disparity, arrays, and `report.json`.

To train the model from scratch and run the full experiment:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_demo.ps1
```

This generates 80 training, 16 validation, and 16 test images, trains for 16 epochs on CPU, saves the best validation checkpoint, evaluates the independent test split, reconstructs a separate stereo scene, runs native analysis, and opens the viewer. Actual training time depends on your CPU.

## 4. Open the project in Visual Studio

1. Use **File → Open → Folder** and select `C:\Dev\VisionMesh` containing `CMakeLists.txt`.
2. Use CMake Presets; select **Windows x64 Release / windows-release**.
3. Wait for CMake configuration, then choose **Build → Build All**.
4. For the first launch, use the viewer command from step 3 in the integrated terminal. It supplies the mesh path explicitly.
5. To debug through Visual Studio, choose `visionmesh_viewer.exe` as the startup target and use **Debug and Launch Settings** to set its argument to the full path of `runs\synthetic\mesh.ply`. Set the working directory to the project root. The executable finds its shaders beside itself.

Use the original folder directly. Creating an extra CMake template is unnecessary. If you already created one, close it and open this extracted folder rather than merging two sets of generated CMake files.

The native Python module is written into `python\visionmesh\_native*.pyd`. It is specific to Python 3.12 and your x64 compiler. Rebuild after changing Python version, architecture, or compiler.

## 5. Run real data

```powershell
.\.venv\Scripts\python.exe -m visionmesh download middlebury --output data/middlebury --scene Motorcycle
.\.venv\Scripts\python.exe -m visionmesh reconstruct --config configs/middlebury.json
.\out\build\windows-release\bin\visionmesh_viewer.exe runs/middlebury/mesh.ply
```

See [docs/DATASETS.md](docs/DATASETS.md) for manual download links. The pretrained model downloads once into PyTorch's model cache. To run only geometry without downloading that model, copy `configs/middlebury.json` and set `"segmentation": "none"`. If the copy is in another directory, adjust its relative file paths.

## Manual setup alternative

Open **Developer PowerShell for VS 2026 (x64)** in the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
$env:PATH = "$PWD\.venv\Scripts;" + $env:PATH
.\.venv\Scripts\cmake.exe --preset windows-release
.\.venv\Scripts\cmake.exe --build --preset windows-release --parallel
.\.venv\Scripts\ctest.exe --preset windows-release
.\.venv\Scripts\python.exe -m visionmesh doctor
```

You can build Python and C++ without the viewer/SDK using `windows-headless` in all three CMake/CTest commands, or by adding `-Headless` to the setup script. Later configure/build `windows-release` after installing Vulkan.

If anything fails, stop at the first error. [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) lists the relevant fixes.
