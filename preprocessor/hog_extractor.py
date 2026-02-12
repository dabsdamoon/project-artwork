"""HOG feature extractor.

Default output length is trimmed to 2915 to align with the paper setup.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import cv2
import numpy as np

from .image_utils import load_rgb_image


@dataclass(frozen=True)
class HOGConfig:
    win_size: tuple[int, int] = (80, 80)
    block_size: tuple[int, int] = (16, 16)
    block_stride: tuple[int, int] = (8, 8)
    cell_size: tuple[int, int] = (8, 8)
    nbins: int = 9
    output_dim: int = 2915


class HOGExtractor:
    """Extract HOG features from an RGB image."""

    def __init__(self, config: HOGConfig | None = None) -> None:
        self.config = config or HOGConfig()
        cfg = self.config
        self._hog = cv2.HOGDescriptor(
            _winSize=cfg.win_size,
            _blockSize=cfg.block_size,
            _blockStride=cfg.block_stride,
            _cellSize=cfg.cell_size,
            _nbins=cfg.nbins,
        )

    def extract(self, image_rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, self.config.win_size, interpolation=cv2.INTER_AREA)

        raw = self._hog.compute(gray).reshape(-1).astype(np.float32)

        if raw.shape[0] >= self.config.output_dim:
            return raw[: self.config.output_dim]

        out = np.zeros((self.config.output_dim,), dtype=np.float32)
        out[: raw.shape[0]] = raw
        return out

    def extract_from_path(self, image_path: str) -> np.ndarray:
        image = load_rgb_image(image_path)
        return self.extract(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract HOG (2915-dim) from an image.")
    parser.add_argument("image_path", help="Path to image")
    args = parser.parse_args()

    ext = HOGExtractor()
    vec = ext.extract_from_path(args.image_path)
    print(f"shape={vec.shape}")
    print(f"dtype={vec.dtype}")
    print(f"first10={vec[:10].tolist()}")


if __name__ == "__main__":
    main()
