"""Perceived colorfulness feature extractor (1 dimension)."""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from .image_utils import load_rgb_image


class ColorfulnessExtractor:
    """Estimate perceived colorfulness from Lab chromaticity spread."""

    def extract(self, image_rgb: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        a = lab[:, :, 1]
        b = lab[:, :, 2]
        mean_a = float(np.mean(a))
        mean_b = float(np.mean(b))
        dist = np.sqrt((a - mean_a) ** 2 + (b - mean_b) ** 2)
        score = float(np.mean(dist))
        return np.asarray([score], dtype=np.float32)

    def extract_from_path(self, image_path: str) -> np.ndarray:
        image = load_rgb_image(image_path)
        return self.extract(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract colorfulness score from an image.")
    parser.add_argument("image_path", help="Path to image")
    args = parser.parse_args()

    ext = ColorfulnessExtractor()
    vec = ext.extract_from_path(args.image_path)
    print(f"shape={vec.shape}")
    print(f"dtype={vec.dtype}")
    print(f"value={float(vec[0])}")


if __name__ == "__main__":
    main()
