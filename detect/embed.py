"""Appearance embeddings: resnet18 (ImageNet) global-pool features, L2-normalised, batched."""
from __future__ import annotations

import cv2
import numpy as np
import torch


class Embedder:
    def __init__(self, device: str = "cuda", half: bool = True, size=(128, 64)):
        import torchvision
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.half = half and self.device == "cuda"
        try:
            w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            m = torchvision.models.resnet18(weights=w)
        except Exception:
            m = torchvision.models.resnet18(weights=None)
        m.fc = torch.nn.Identity()
        self.model = m.eval().to(self.device)
        if self.half:
            self.model.half()
        self.size = size  # (h, w)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, crops, batch: int = 64) -> np.ndarray:
        if len(crops) == 0:
            return np.zeros((0, 512), np.float32)
        h, w = self.size
        outs = []
        for i in range(0, len(crops), batch):
            arr = np.stack([cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (w, h)) for c in crops[i:i + batch]])
            x = torch.from_numpy(arr).to(self.device).permute(0, 3, 1, 2).float() / 255.0
            x = (x - self.mean) / self.std
            if self.half:
                x = x.half()
            f = self.model(x).float()
            f = torch.nn.functional.normalize(f, dim=1)
            outs.append(f.cpu().numpy())
        return np.concatenate(outs, 0)
