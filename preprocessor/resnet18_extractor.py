"""ResNet18 logits feature extractor (1000 dimensions)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from .image_utils import load_rgb_image


@dataclass(frozen=True)
class ResNet18Config:
    weights: str | None = "DEFAULT"
    device: str | None = None


class ResNet18Extractor:
    """Extract 1000-dim ImageNet logits from ResNet18."""

    def __init__(self, config: ResNet18Config | None = None) -> None:
        self.config = config or ResNet18Config()
        try:
            import torch
            from torchvision import models
            from torchvision.transforms import Compose, Normalize, Resize, ToTensor
        except ImportError as exc:
            raise ImportError(
                "ResNet18Extractor requires torch and torchvision. "
                "Install them before using this extractor."
            ) from exc

        self._torch = torch

        if self.config.device:
            self.device = torch.device(self.config.device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.config.weights == "DEFAULT":
            weights = models.ResNet18_Weights.DEFAULT
            self._transform = weights.transforms()
            self._model = models.resnet18(weights=weights)
        elif self.config.weights is None:
            self._transform = Compose(
                [
                    Resize((224, 224)),
                    ToTensor(),
                    Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ]
            )
            self._model = models.resnet18(weights=None)
        else:
            raise ValueError("weights must be 'DEFAULT' or None")

        self._model.eval()
        self._model.to(self.device)

    def extract(self, image_rgb: np.ndarray) -> np.ndarray:
        from PIL import Image

        img = Image.fromarray(image_rgb)
        x = self._transform(img).unsqueeze(0).to(self.device)
        with self._torch.no_grad():
            logits = self._model(x).squeeze(0).detach().cpu().numpy().astype(np.float32)
        return logits

    def extract_from_path(self, image_path: str) -> np.ndarray:
        image = load_rgb_image(image_path)
        return self.extract(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract ResNet18 logits (1000-dim) from an image.")
    parser.add_argument("image_path", help="Path to image")
    parser.add_argument(
        "--weights",
        choices=["DEFAULT", "none"],
        default="DEFAULT",
        help="Use pretrained ImageNet weights (DEFAULT) or random init (none).",
    )
    parser.add_argument("--device", default=None, help="torch device, e.g. cpu or cuda")
    args = parser.parse_args()

    weights = None if args.weights == "none" else "DEFAULT"
    ext = ResNet18Extractor(ResNet18Config(weights=weights, device=args.device))
    vec = ext.extract_from_path(args.image_path)
    print(f"shape={vec.shape}")
    print(f"dtype={vec.dtype}")
    print(f"first10={vec[:10].tolist()}")


if __name__ == "__main__":
    main()
