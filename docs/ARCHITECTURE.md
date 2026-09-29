# Architecture and contracts

## Data flow

Calibration supplies intrinsics, distortion, and optionally stereo extrinsics. For raw paired captures, OpenCV rectifies both images first. Pre-rectified Middlebury or synthetic images enter directly. OpenCV computes dense disparity and sparse feature matches. PyTorch predicts one semantic class per source pixel. Reconstruction projects valid pixels into metric 3D and constructs a filtered triangle grid. Labels and RGB are sampled at the same pixels as the vertices. Native C++ receives vertex, index, and label tensors and computes geometry/topology results. PLY exports feed the Vulkan viewer; NPZ/JSON retain full analysis for experiments.

The tasks share clear boundaries: `calibration.py`, `stereo.py`, `learning.py`, `native.py`, `pipeline.py`, and `viewer/`. Reconstruction does not read ground truth. Ground truth is loaded only after the reconstruction has been computed, for evaluation.

## Camera geometry

Coordinates are left rectified camera coordinates, X right, Y down, Z forward. World units are metres. For disparity `d = x_left - x_right`, `doffs = cx_right - cx_left`:

```text
Z = fx * baseline_m / (d + doffs)
X = (u - cx_left) * Z / fx
Y = (v - cy_left) * Z / fy
```

Middlebury's baseline is converted from millimetres to metres. Resizing scales focal lengths and principal points, including disparity offset, and scales reference disparity by the horizontal ratio. The input pair must have the same resolution as its calibration before this controlled resize. All cameras are pinhole/horizontal stereo in this release; there is no fisheye model or rolling-shutter correction.

StereoSGBM outputs fixed-point disparities; the code divides by 16. A separately computed reverse disparity map checks consistency at the corresponding right pixel. Invalid correspondences, nonpositive adjusted disparity, nonfinite depth and excessive depth are removed. Holes are preserved. Grid triangles crossing configured relative depth jumps are rejected.

Sparse matching uses ORB/Hamming, a two-neighbor ratio test, mutual matches and the known rectified epipolar geometry. The accepted matches use `cv2.triangulatePoints` with calibrated projection matrices. A fundamental matrix is not re-estimated from the synthetic planar scene.

## Exact zero-copy boundary

| Input | Contract |
|---|---|
| Vertex tensor | CPU, float32, dense, contiguous, shape N x 3 |
| Face tensor | CPU, int64, dense, contiguous, shape M x 3 |
| Label tensor | CPU, int64, dense, contiguous, shape N |
| Lifetime | Python arrays/tensors remain alive until the synchronous native call returns |
| Threading | Native computation releases the GIL; the caller must not mutate the same storage concurrently |
| Gradient behavior | Detach shares storage but native results are outside autograd |

`tensor.detach().numpy()` shares ordinary CPU storage. The binding uses `py::array_t<T, py::array::c_style>` without force-casting, plus `py::arg(...).noconvert()`. It rejects incompatible types, strides, alignment and shapes. Tensor and native buffer pointer equality is checked by the tests and reported by the pipeline.

This does **not** make the entire application zero-copy. Resizing, selecting valid vertices, allocating outputs, serializing files, moving CUDA results to CPU, and uploading data for Vulkan allocate/copy data as needed. The precise guarantee is no additional input data copy at the supported **CPU tensor → NumPy view → C++ processing** boundary. CUDA tensor pointers are never dereferenced by CPU code. No LibTorch dependency or C++ PyTorch ABI coupling is needed.

Native outputs are independent arrays. There is no in-place edit of tensors and no background native job that outlives borrowed Python input.

## Mesh diagnostics

The C++ kernel validates index ranges and finite coordinates before reading indexed vertices. It computes bounds, triangle area, area-weighted normals, duplicates, degenerate faces, unique edges, open boundary edges, edges with more than two incident faces, inconsistent edge orientation, and connected components including isolated vertices.

The area epsilon is in square world units (m² for generated reconstruction). Faces at or below this area are excluded from edge topology, normals, area and signed-volume accumulation. Duplicate non-degenerate faces are counted and still contribute to these aggregates; the report exposes the defect rather than silently repairing it. Label-crossing edge detection operates on the supplied face connectivity.

`closed_edge_manifold` means the implemented edge/duplicate/degeneracy/isolation checks passed. It does not certify vertex-manifoldness, absence of self-intersection, nesting orientation, or a valid CAD solid. `signed_volume` is the oriented triangle integral and is not an enclosed physical volume for an open depth surface. The demo intentionally produces an open mesh and reports `closed_edge_manifold: false`.

Segmentation crossing edges connect vertices with different predicted labels; they are an edge-based visualization, not an exact reconstructed continuous class contour. The source-image overlay contains actual adjacent-pixel label contours.

## Vulkan design

The viewer uses GLFW for the window/surface and Vulkan for rendering. The OpenCV package is headless because OpenCV is not the viewport backend. Vertex/index buffers, swapchain images, image views, depth image, framebuffers, shader modules, pipelines, command buffer, semaphore and fence lifetimes are explicit.

One frame is submitted at a time for a simple, inspectable synchronization model. Acquire synchronization is reused after the submission fence; render-finished semaphores belong to individual swapchain images, so presentation waits finish before they are reused. Resize and reload wait for device idle before replacing resources. The depth attachment is shared only across serialized frames. Initialization failures are cleaned up by the renderer destructor.

RGB and label colors share vertex geometry. Triangle, line and point pipelines avoid requiring non-solid-fill or wide-line device features. Overlay lines are depth-tested; a small triangle depth bias makes them visible. The inspection copy of geometry is centered and uniformly scaled to fit the camera, with a rigid coordinate flip for Y-up presentation. Exported metric vertex coordinates remain unchanged.

The PLY reader supports ASCII 1.0, named x/y/z properties, optional RGB and labels, and triangle faces (or no faces). Binary PLY, OBJ, glTF and arbitrary polygon triangulation are not implemented. Use this pipeline's PLY writer or convert third-party meshes to this supported format first.

## Experiments

Training logs per-epoch loss and validation metrics; the best validation mIoU checkpoint is retained. The test split is evaluated independently after training. The manifest disallows identical image paths across splits; near-duplicate scenes or repeated subjects still require careful splitting by the dataset author. Ignore label 255 is excluded from both loss and confusion matrices. Mean IoU includes classes present in either targets or predictions and excludes absent classes.

The small U-Net trains from scratch on your supplied classes. DeepLabV3 is a separate pretrained inference option, not automatically fine-tuned by the `train` command. Replace the model architecture in `learning.py` if you want another training architecture, and version its checkpoint format accordingly.

References:

- https://docs.opencv.org/4.12.0/d9/d0c/group__calib3d.html
- https://docs.pytorch.org/docs/stable/generated/torch.Tensor.numpy.html
- https://pybind11.readthedocs.io/en/stable/advanced/pycpp/numpy.html
- https://vision.middlebury.edu/stereo/data/scenes2014/
