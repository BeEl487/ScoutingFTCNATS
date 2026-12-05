"""YOLO detector (ultralytics) from .pt (fp16) or TensorRT .engine; batched."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class Detector:
    def __init__(self, weights, imgsz: int = 1280, half: bool = True, conf: float = 0.25, batch: int = 8,
                 device=0, iou: float = 0.5):
        from ultralytics import YOLO
        self.weights = str(weights)
        self.is_engine = self.weights.endswith(".engine")
        self.model = YOLO(self.weights, task="detect")
        self.imgsz, self.conf, self.batch, self.iou = imgsz, conf, batch, iou
        import torch
        self.device = device if torch.cuda.is_available() else "cpu"
        self.half = bool(half) and self.device != "cpu"
        self.precision = "trt_fp16" if self.is_engine else ("pt_fp16" if self.half else "pt_fp32")

    def __call__(self, frames):
        """list[bgr] -> list[dict(xyxy Nx4, conf N, cls N)]"""
        out = []
        for i in range(0, len(frames), self.batch):
            chunk = list(frames[i:i + self.batch])
            res = self.model.predict(chunk, imgsz=self.imgsz, conf=self.conf, iou=self.iou, half=self.half,
                                     device=self.device, verbose=False)
            for r in res:
                b = r.boxes
                if b is None or len(b) == 0:
                    out.append(dict(xyxy=np.zeros((0, 4), np.float32), conf=np.zeros(0, np.float32),
                                    cls=np.zeros(0, np.int64)))
                else:
                    out.append(dict(xyxy=b.xyxy.cpu().numpy().astype(np.float32),
                                    conf=b.conf.cpu().numpy().astype(np.float32),
                                    cls=b.cls.cpu().numpy().astype(np.int64)))
        return out


def export_engine(weights, imgsz: int = 1280, batch: int = 16) -> str:
    """Build a TensorRT FP16 engine (dynamic batch). Raises RuntimeError if TensorRT is unavailable."""
    try:
        import tensorrt  # noqa: F401
    except Exception as e:
        raise RuntimeError(f"TensorRT is not available in this environment ({e}); "
                           "keep using the .pt fp16 path.") from e
    from ultralytics import YOLO
    path = YOLO(str(weights)).export(format="engine", half=True, dynamic=True, batch=batch, imgsz=imgsz,
                                     device=0, workspace=4)
    return str(path)


# Spec also lists it as Detector.export_engine
Detector.export_engine = staticmethod(export_engine)
