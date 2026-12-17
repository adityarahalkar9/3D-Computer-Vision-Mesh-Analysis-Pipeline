"""Run with .venv Python after building the native extension."""
import torch
from visionmesh.native import analyze, extension, tensorView

vertices = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
faces = torch.tensor([[0, 1, 2]], dtype=torch.int64)
labels = torch.tensor([0, 1, 1], dtype=torch.int64)
view = tensorView(vertices, torch.float32)
print("PyTorch address:", vertices.data_ptr())
print("C++ input address:", extension().bufferAddress(view))
print(analyze(vertices, faces, labels)["stats"])
