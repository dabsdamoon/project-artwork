"""GIST feature extractor.

Design target: 960 dimensions (16 spatial cells x 60 Gabor filters).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import cv2
import numpy as np

from .image_utils import load_rgb_image


@dataclass(frozen=True)
class GISTConfig:
    image_size: int = 128
    grid_size: int = 4
    kernel_size: int = 17
    sigma_base: float = 2.0
    scales: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0, 6.0)
    orientations_per_scale: tuple[int, ...] = (12, 12, 12, 12, 12)


class GISTExtractor:
    """Extract a fixed-length GIST descriptor from an RGB image."""

    def __init__(self, config: GISTConfig | None = None) -> None:
        self.config = config or GISTConfig()
        self._kernels = self._build_filter_bank()

    def _build_filter_bank(self) -> list[np.ndarray]:
        kernels: list[np.ndarray] = []
        cfg = self.config
        for sigma, n_theta in zip(cfg.scales, cfg.orientations_per_scale):
            lam = 4.0 * sigma
            gamma = 0.5
            for t in range(n_theta):
                theta = np.pi * t / n_theta
                kernel = cv2.getGaborKernel(
                    (cfg.kernel_size, cfg.kernel_size),
                    sigma=sigma + cfg.sigma_base,
                    theta=theta,
                    lambd=lam,
                    gamma=gamma,
                    psi=0.0,
                    ktype=cv2.CV_32F,
                )
                kernels.append(kernel)
        return kernels

    def _pool_grid(self, arr: np.ndarray) -> np.ndarray:
        cfg = self.config
        h, w = arr.shape
        gh = h // cfg.grid_size
        gw = w // cfg.grid_size
        pooled: list[float] = []
        for i in range(cfg.grid_size):
            for j in range(cfg.grid_size):
                patch = arr[i * gh : (i + 1) * gh, j * gw : (j + 1) * gw]
                pooled.append(float(np.mean(patch)))
        return np.asarray(pooled, dtype=np.float32)

    def extract(self, image_rgb: np.ndarray) -> np.ndarray:
        cfg = self.config
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (cfg.image_size, cfg.image_size), interpolation=cv2.INTER_AREA)
        gray_f = gray.astype(np.float32) / 255.0

        feats: list[np.ndarray] = []
        for kernel in self._kernels:
            response = cv2.filter2D(gray_f, cv2.CV_32F, kernel)
            magnitude = np.abs(response)
            feats.append(self._pool_grid(magnitude))

        out = np.concatenate(feats, axis=0).astype(np.float32)
        return out

    def extract_from_path(self, image_path: str) -> np.ndarray:
        image = load_rgb_image(image_path)
        return self.extract(image)


class GTISTExtractor(GISTExtractor):
    """Alias for typo-compatible naming."""


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract GIST (960-dim) from an image.")
    parser.add_argument("image_path", help="Path to image")
    args = parser.parse_args()

    ext = GISTExtractor()
    vec = ext.extract_from_path(args.image_path)
    print(f"shape={vec.shape}")
    print(f"dtype={vec.dtype}")
    print(f"first10={vec[:10].tolist()}")


if __name__ == "__main__":
    main()
