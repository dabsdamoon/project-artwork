"""Color histogram feature extractor.

Default: 16 bins per RGB channel -> 4096-dimensional vector.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from .image_utils import load_rgb_image


@dataclass(frozen=True)
class ColorHistogramConfig:
    bins_per_channel: int = 16
    normalize: bool = True


class ColorHistogramExtractor:
    """Extract RGB 3D color histogram features."""

    def __init__(self, config: ColorHistogramConfig | None = None) -> None:
        self.config = config or ColorHistogramConfig()

    def extract(self, image_rgb: np.ndarray) -> np.ndarray:
        bins = self.config.bins_per_channel
        hist, _ = np.histogramdd(
            image_rgb.reshape(-1, 3),
            bins=(bins, bins, bins),
            range=((0, 256), (0, 256), (0, 256)),
        )
        out = hist.astype(np.float32).reshape(-1)
        if self.config.normalize and out.sum() > 0:
            out = out / out.sum()
        return out

    def extract_from_path(self, image_path: str) -> np.ndarray:
        image = load_rgb_image(image_path)
        return self.extract(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract color histogram (4096-dim) from an image.")
    parser.add_argument("image_path", help="Path to image")
    args = parser.parse_args()

    ext = ColorHistogramExtractor()
    vec = ext.extract_from_path(args.image_path)
    print(f"shape={vec.shape}")
    print(f"dtype={vec.dtype}")
    print(f"sum={float(vec.sum())}")
    print(f"first10={vec[:10].tolist()}")


if __name__ == "__main__":
    main()
