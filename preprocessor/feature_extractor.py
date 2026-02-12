"""Unified feature extractor orchestrating all image feature modules."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from .color_histogram_extractor import ColorHistogramExtractor
from .colorfulness_extractor import ColorfulnessExtractor
from .complexity_extractor import ComplexityExtractor
from .gist_extractor import GISTExtractor
from .hog_extractor import HOGExtractor
from .image_utils import load_rgb_image
from .resnet18_extractor import ResNet18Config, ResNet18Extractor


@dataclass
class FeatureExtractionResult:
    gist: np.ndarray
    hog: np.ndarray
    color_histogram: np.ndarray
    resnet18: np.ndarray
    colorfulness: np.ndarray
    complexity: np.ndarray

    @property
    def combined(self) -> np.ndarray:
        return np.concatenate(
            [
                self.gist,
                self.hog,
                self.color_histogram,
                self.resnet18,
                self.colorfulness,
                self.complexity,
            ],
            axis=0,
        ).astype(np.float32)

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "gist": self.gist,
            "hog": self.hog,
            "color_histogram": self.color_histogram,
            "resnet18": self.resnet18,
            "colorfulness": self.colorfulness,
            "complexity": self.complexity,
            "combined": self.combined,
        }


class FeatureExtractor:
    """Run all configured image feature extractors and return one result object."""

    def __init__(
        self,
        resnet_weights: str | None = "DEFAULT",
        device: str | None = None,
    ) -> None:
        self.gist_extractor = GISTExtractor()
        self.hog_extractor = HOGExtractor()
        self.color_histogram_extractor = ColorHistogramExtractor()
        self.resnet18_extractor = ResNet18Extractor(
            ResNet18Config(weights=resnet_weights, device=device)
        )
        self.colorfulness_extractor = ColorfulnessExtractor()
        self.complexity_extractor = ComplexityExtractor()

    def extract(self, image_rgb: np.ndarray) -> FeatureExtractionResult:
        gist = self.gist_extractor.extract(image_rgb)
        hog = self.hog_extractor.extract(image_rgb)
        color_hist = self.color_histogram_extractor.extract(image_rgb)
        resnet = self.resnet18_extractor.extract(image_rgb)
        colorfulness = self.colorfulness_extractor.extract(image_rgb)
        complexity = self.complexity_extractor.extract(image_rgb)

        return FeatureExtractionResult(
            gist=gist,
            hog=hog,
            color_histogram=color_hist,
            resnet18=resnet,
            colorfulness=colorfulness,
            complexity=complexity,
        )

    def extract_from_path(self, image_path: str) -> FeatureExtractionResult:
        image = load_rgb_image(image_path)
        return self.extract(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract all visual features from one image.")
    parser.add_argument("image_path", help="Path to image")
    parser.add_argument(
        "--resnet-weights",
        choices=["DEFAULT", "none"],
        default="DEFAULT",
        help="ResNet18 weights to use.",
    )
    parser.add_argument("--device", default=None, help="torch device, e.g. cpu or cuda")
    args = parser.parse_args()

    weights = None if args.resnet_weights == "none" else "DEFAULT"
    extractor = FeatureExtractor(resnet_weights=weights, device=args.device)
    result = extractor.extract_from_path(args.image_path)
    feats = result.as_dict()
    for name in ["gist", "hog", "color_histogram", "resnet18", "colorfulness", "complexity", "combined"]:
        arr = feats[name]
        print(f"{name}: shape={arr.shape}, dtype={arr.dtype}")


if __name__ == "__main__":
    main()
