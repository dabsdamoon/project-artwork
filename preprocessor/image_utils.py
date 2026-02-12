"""Shared image loading helpers for feature extraction."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_rgb_image(image_path: str | Path, resize_to: tuple[int, int] | None = None) -> np.ndarray:
    """Load an image from disk and return RGB uint8 ndarray (H, W, 3)."""
    path = str(image_path)
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if resize_to is not None:
        bgr = cv2.resize(bgr, resize_to, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def to_float01(image_rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image to float32 in [0, 1]."""
    if image_rgb.dtype == np.uint8:
        return image_rgb.astype(np.float32) / 255.0
    out = image_rgb.astype(np.float32)
    if out.max() > 1.0:
        out = out / 255.0
    return np.clip(out, 0.0, 1.0)
