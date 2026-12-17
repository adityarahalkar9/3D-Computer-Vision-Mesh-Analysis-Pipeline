"""The boundary is zero-copy only for these exact CPU layouts."""
import numpy as np
import torch


def extension():
    try:
        from . import _native
    except ImportError as exc:
        raise RuntimeError("Native module missing. Build the CMake _native target using this Python interpreter.") from exc
    return _native


def tensorView(tensor: torch.Tensor, dtype: torch.dtype) -> np.ndarray:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Expected a PyTorch tensor")
    if tensor.device.type != "cpu" or tensor.dtype != dtype or not tensor.is_contiguous():
        raise ValueError(f"Requires a contiguous CPU tensor with dtype {dtype}; convert explicitly before calling")
    if tensor.layout != torch.strided or tensor.is_conj() or tensor.is_neg():
        raise ValueError("Requires ordinary dense storage without conjugate/negative view bits")
    result = tensor.detach().numpy()
    if tensor.numel() and result.__array_interface__["data"][0] != tensor.data_ptr():
        raise RuntimeError("Unexpected copy at the tensor boundary")
    return result


def analyze(vertices: torch.Tensor, faces: torch.Tensor, labels: torch.Tensor | None = None):
    """Synchronous read-only operation. Do not concurrently mutate input storage.

    NumPy objects retain tensor storage while C++ borrows pointers and releases
    the GIL. No torch C++ ABI or LibTorch installation is required.
    """
    vertices_np = tensorView(vertices, torch.float32)
    faces_np = tensorView(faces, torch.int64)
    module = extension()
    result = module.analyze(vertices_np, faces_np)
    result["input_pointer_matches"] = module.bufferAddress(vertices_np) == vertices.data_ptr() if vertices.numel() else True
    if labels is not None:
        result["segmentation_edges"] = module.segmentationEdges(vertices_np, faces_np, tensorView(labels, torch.int64))
    return result


def refineLabels3d(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    labels: torch.Tensor,
    iterations: int = 2,
    min_component_vertices: int = 12,
    max_relative_depth_jump: float = 0.08,
    max_edge_length_m: float = 0.0,
):
    """Zero-copy C++ 3D-aware label refinement across smooth geometry edges."""
    vertices_np = tensorView(vertices, torch.float32)
    faces_np = tensorView(faces, torch.int64)
    labels_np = tensorView(labels, torch.int64)
    return extension().refineLabels3d(
        vertices_np,
        faces_np,
        labels_np,
        int(iterations),
        int(min_component_vertices),
        float(max_relative_depth_jump),
        float(max_edge_length_m),
    )


def splitInstances3d(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    class_labels: torch.Tensor,
    min_instance_vertices: int = 16,
    background_label: int = 0,
):
    """Zero-copy C++ 3D connected-component instance splitting per semantic class."""
    vertices_np = tensorView(vertices, torch.float32)
    faces_np = tensorView(faces, torch.int64)
    labels_np = tensorView(class_labels, torch.int64)
    return extension().splitInstances3d(
        vertices_np,
        faces_np,
        labels_np,
        int(min_instance_vertices),
        int(background_label),
    )


def readMesh(filename: str):
    """Load a binary/ASCII PLY or STL mesh through the C++ core."""
    return extension().readMesh(str(filename))
