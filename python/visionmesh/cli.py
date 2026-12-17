import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(prog="visionmesh", description="Calibrated stereo to labeled meshes, backed by C++ and Vulkan")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Generate data, train, evaluate, reconstruct, analyze, and export")
    demo.add_argument("--output", default="runs/demo")
    demo.add_argument("--epochs", type=int, default=16)
    generate = sub.add_parser("generate", help="Generate replaceable synthetic training/stereo data")
    generate.add_argument("--output", default="data/synthetic")
    dl = sub.add_parser("download", help="Download public images and calibration")
    dl.add_argument("dataset", choices=["middlebury", "calibration"])
    dl.add_argument("--output", required=True)
    dl.add_argument("--scene", default="Motorcycle")
    dl.add_argument("--no-ground-truth", action="store_true")
    calibration = sub.add_parser("calibrate", help="Mono or paired stereo chessboard calibration")
    calibration.add_argument("--left", required=True, help="Quoted image glob")
    calibration.add_argument("--right", help="Optional equally sorted synchronized image glob")
    calibration.add_argument("--board", nargs=2, type=int, default=[9, 6], metavar=("COLUMNS", "ROWS"))
    calibration.add_argument("--square-m", type=float, default=.025)
    calibration.add_argument("--output", required=True)
    training = sub.add_parser("train")
    training.add_argument("--manifest", required=True)
    training.add_argument("--output", default="runs/training")
    training.add_argument("--epochs", type=int, default=16)
    training.add_argument("--batch-size", type=int, default=8)
    training.add_argument("--learning-rate", type=float, default=.002)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--size", nargs=2, type=int, default=[96, 128], metavar=("HEIGHT", "WIDTH"))
    training.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--manifest", required=True)
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--split", default="test", choices=["train", "val", "test"])
    evaluation.add_argument("--output", default="runs/evaluation.json")
    evaluation.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    reconstruction = sub.add_parser("reconstruct")
    reconstruction.add_argument("--config", required=True)
    sub.add_parser("doctor", help="Print interpreter/dependencies and verify the native bridge")
    args = parser.parse_args()
    try:
        from .io import writeJson
        if args.command == "demo":
            from .datasets import MakeSynthetic
            from .learning import Train, Evaluate
            from .pipeline import RunConfig
            output = Path(args.output).resolve()
            manifest = MakeSynthetic(output/"dataset")
            checkpoint = Train(manifest, output/"training", epochs=args.epochs)
            metrics = Evaluate(manifest, checkpoint)
            writeJson(output/"test_metrics.json", metrics)
            config = {"left": "dataset/stereo/im0.png", "right": "dataset/stereo/im1.png", "calibration": "dataset/stereo/camera.json",
                      "ground_truth": "dataset/stereo/disp0.npy", "output": "reconstruction", "segmentation": "tiny",
                      "checkpoint": "training/best.pt", "mesh_stride": 2, "num_disparities": 48, "max_width": 320}
            writeJson(output/"demo.json", config)
            RunConfig(config, output)
            print(f"Held-out synthetic test mIoU: {metrics['mean_iou']:.4f}")
            print(f"Open {output/'reconstruction/mesh.ply'} in visionmesh_viewer.")
        elif args.command == "generate":
            from .datasets import MakeSynthetic
            print(MakeSynthetic(args.output))
        elif args.command == "download":
            from .downloads import Middlebury, CalibrationImages
            print(Middlebury(args.output, args.scene, not args.no_ground_truth) if args.dataset == "middlebury" else CalibrationImages(args.output))
        elif args.command == "calibrate":
            from .calibration import Calibrate
            result = Calibrate(args.left, args.output, tuple(args.board), args.square_m, args.right)
            print(f"Calibration RMS: {result['rms_px']:.4f} px. Saved {args.output}")
        elif args.command == "train":
            from .learning import Train
            print(Train(args.manifest, args.output, args.epochs, args.batch_size, args.learning_rate, args.seed, tuple(args.size), args.device))
        elif args.command == "evaluate":
            from .learning import Evaluate
            result = Evaluate(args.manifest, args.checkpoint, args.split, args.device)
            writeJson(args.output, result)
            print(json.dumps(result, indent=2))
        elif args.command == "reconstruct":
            from .pipeline import Run
            Run(args.config)
        else:
            import numpy as np
            import cv2
            import torch
            from .native import analyze
            print(f"Python: {sys.executable}\nNumPy: {np.__version__}\nOpenCV: {cv2.__version__}\nPyTorch: {torch.__version__}")
            vertices = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], dtype=torch.float32)
            result = analyze(vertices, torch.tensor([[0, 1, 2]], dtype=torch.int64))
            print(f"Native triangle area: {result['stats']['surface_area']}; zero-copy: {result['input_pointer_matches']}")
        return 0
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        print(f"VisionMesh: {error}", file=sys.stderr)
        return 1
