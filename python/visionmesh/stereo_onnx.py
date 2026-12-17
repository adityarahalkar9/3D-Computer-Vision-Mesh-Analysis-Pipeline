"""Pluggable ONNX Runtime learned stereo disparity backend (RAFT/IGEV/CREStereo/MobileStereoNet)."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class OnnxStereoConfig:
    model_path: str
    pad_divisor: int = 32
    normalization: str = "imagenet"  # "imagenet", "unit" ([0,1]), or "raw" ([0,255])
    device: str = "auto"             # "auto", "cuda", or "cpu"
    min_disparity: float = 0.5
    max_disparity: float = 256.0
    lr_check: bool = False
    lr_threshold: float = 1.5


def padToDivisor(image: np.ndarray, divisor: int) -> tuple[np.ndarray, int, int]:
    """Reflect-pad (H, W, 3) image on bottom/right so H and W are divisible by divisor."""
    if divisor <= 1:
        return image, 0, 0
    h, w = image.shape[:2]
    pad_h = (divisor - (h % divisor)) % divisor
    pad_w = (divisor - (w % divisor)) % divisor
    if pad_h == 0 and pad_w == 0:
        return image, 0, 0
    padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    return padded, pad_h, pad_w


def preprocessStereoTensor(rgb: np.ndarray, normalization: str = "imagenet") -> np.ndarray:
    """Convert RGB uint8 (H, W, 3) to contiguous NCHW float32 tensor."""
    arr = rgb.astype(np.float32)
    if normalization == "unit":
        arr /= 255.0
    elif normalization == "imagenet":
        arr /= 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
    elif normalization == "raw":
        pass
    else:
        raise ValueError(f"Unsupported stereo normalization: {normalization}")
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def selectProviders(device: str = "auto") -> list[str]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if device == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(f"CUDAExecutionProvider requested but available providers are: {available}")
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class OnnxStereoMatcher:
    def __init__(self, config: OnnxStereoConfig):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is required for stereo_backend='onnx'. "
                "Install onnxruntime (or onnxruntime-gpu) in your .venv."
            ) from exc

        model_path = Path(config.model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX stereo model not found: {model_path}")

        self.config = config
        self.providers = selectProviders(config.device)
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=self.providers)
        inputs = self.session.get_inputs()
        if len(inputs) < 2:
            raise ValueError(f"ONNX stereo model must accept at least 2 inputs (left, right), found {len(inputs)}")
        self.left_name = inputs[0].name
        self.right_name = inputs[1].name
        self.output_name = self.session.get_outputs()[0].name

    def _runPair(self, left_rgb: np.ndarray, right_rgb: np.ndarray) -> np.ndarray:
        h, w = left_rgb.shape[:2]
        left_pad, _, _ = padToDivisor(left_rgb, self.config.pad_divisor)
        right_pad, _, _ = padToDivisor(right_rgb, self.config.pad_divisor)
        left_tensor = preprocessStereoTensor(left_pad, self.config.normalization)
        right_tensor = preprocessStereoTensor(right_pad, self.config.normalization)
        raw = self.session.run([self.output_name], {self.left_name: left_tensor, self.right_name: right_tensor})[0]
        disp = np.squeeze(raw).astype(np.float32)
        if disp.ndim != 2:
            raise ValueError(f"Unexpected ONNX stereo output shape: {raw.shape}")
        # Some stereo models output negative disparity; normalize to positive pixel shift.
        if np.isfinite(disp).any() and np.nanmedian(disp) < 0.0:
            disp = -disp
        return np.ascontiguousarray(disp[:h, :w], dtype=np.float32)

    def compute(self, left_rgb: np.ndarray, right_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if left_rgb.shape != right_rgb.shape or left_rgb.ndim != 3 or left_rgb.shape[2] != 3:
            raise ValueError("Stereo images must be equal-sized RGB arrays")
        disp = self._runPair(left_rgb, right_rgb)
        valid = np.isfinite(disp) & (disp >= self.config.min_disparity) & (disp <= self.config.max_disparity)

        if self.config.lr_check:
            # Horizontal flip trick: flipping both images swaps left/right epipolar direction
            # so the same model computes right-to-left disparity without a separate head.
            rev_disp = np.fliplr(self._runPair(np.fliplr(right_rgb), np.fliplr(left_rgb)))
            y, x = np.indices(disp.shape)
            xr = np.rint(x - disp).astype(np.int32)
            in_bounds = (xr >= 0) & (xr < disp.shape[1])
            sampled = rev_disp[y, np.clip(xr, 0, disp.shape[1] - 1)]
            valid &= in_bounds & np.isfinite(sampled) & (np.abs(disp - sampled) <= self.config.lr_threshold)

        return disp, valid


def computeOnnxDisparity(left_rgb: np.ndarray, right_rgb: np.ndarray, config: OnnxStereoConfig) -> tuple[np.ndarray, np.ndarray]:
    matcher = OnnxStereoMatcher(config)
    return matcher.compute(left_rgb, right_rgb)
