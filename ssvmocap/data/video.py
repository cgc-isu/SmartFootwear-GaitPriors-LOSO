from __future__ import annotations
from functools import lru_cache
import cv2
import numpy as np
import torch
from torchvision.transforms import functional as TF

@lru_cache(maxsize=8)
def _capture(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened(): raise FileNotFoundError(f"Cannot open video: {path}")
    return cap

def read_frame(path: str, index: int) -> np.ndarray:
    cap = _capture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, bgr = cap.read()
    if not ok: raise RuntimeError(f"Cannot read frame {index} from {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

def crop_gaze(frame: np.ndarray, x: float, y: float, size: int, y_origin: str = "top") -> np.ndarray:
    h, w = frame.shape[:2]
    if y_origin == "bottom": y = 1.0 - y
    cx, cy = int(np.clip(x, 0, 1) * (w - 1)), int(np.clip(y, 0, 1) * (h - 1))
    half = size // 2
    padded = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_REFLECT_101)
    return padded[cy:cy+size, cx:cx+size]

def to_tensor(frame: np.ndarray, size: tuple[int,int]) -> torch.Tensor:
    t = TF.to_tensor(frame)
    t = TF.resize(t, list(size), antialias=True)
    return TF.normalize(t, mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
