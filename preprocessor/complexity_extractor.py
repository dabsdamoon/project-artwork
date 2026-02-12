"""Perceived complexity feature extractor (1 dimension)."""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from .image_utils import load_rgb_image


class ComplexityExtractor:
    """Estimate visual complexity via Canny edge density on HSV saturation."""

    def __init__(self, canny_low: int = 100, canny_high: int = 200) -> None:
        self.canny_low = canny_low
        self.canny_high = canny_high

    def extract(self, image_rgb: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        saturation = hsv[:, :, 1]
        edges = cv2.Canny(saturation, self.canny_low, self.canny_high)
        score = float(np.mean(edges > 0))
        return np.asarray([score], dtype=np.float32)

    def extract_from_path(self, image_path: str) -> np.ndarray:
        image = load_rgb_image(image_path)
        return self.extract(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract complexity score from an image.")
    parser.add_argument("image_path", help="Path to image")
    parser.add_argument("--canny-low", type=int, default=100)
    parser.add_argument("--canny-high", type=int, default=200)
    args = parser.parse_args()

    ext = ComplexityExtractor(canny_low=args.canny_low, canny_high=args.canny_high)
    vec = ext.extract_from_path(args.image_path)
    print(f"shape={vec.shape}")
    print(f"dtype={vec.dtype}")
    print(f"value={float(vec[0])}")


if __name__ == "__main__":
    main()
