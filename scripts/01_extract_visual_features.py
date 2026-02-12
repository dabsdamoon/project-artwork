#!/usr/bin/env python3
"""Batch visual feature extraction for all 34,200 artwork images.

Two-phase parallel extraction:
  Phase 1 — ResNet18 (GPU-batched via DataLoader)
  Phase 2 — CPU extractors (multiprocessed via Pool)

Usage:
    python scripts/01_extract_visual_features.py
    python scripts/01_extract_visual_features.py --device cuda --batch-size 64
    python scripts/01_extract_visual_features.py --device cuda --resume
    python scripts/01_extract_visual_features.py --num-workers 4

Runtime: ~20-30 min with GPU + multiprocessing (was ~3-5 hours sequential).
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# Ensure repo root is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.config import (  # noqa: E402
    CASE_ID_COL,
    FEATURES_DIR,
    METADATA_CSV,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Feature dimensions expected from the preprocessor
FEATURE_SPECS: dict[str, int] = {
    "gist": 960,
    "hog": 2915,
    "color_histogram": 4096,
    "resnet18": 1000,
    "colorfulness": 1,
    "complexity": 1,
}

CPU_FEATURE_NAMES = ("gist", "hog", "color_histogram", "colorfulness", "complexity")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    cpu_count = os.cpu_count() or 2
    default_workers = min(cpu_count - 1, 8)

    parser = argparse.ArgumentParser(
        description="Batch-extract visual features from artwork images.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device for ResNet18 (e.g. 'cpu', 'cuda'). Auto-selects if omitted.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip extraction if output files already exist.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for ResNet18 GPU inference (default: 64).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=default_workers,
        help=f"Number of CPU workers for parallel extraction (default: {default_workers}).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Resume check
# ---------------------------------------------------------------------------
def _all_outputs_exist(out_dir: Path, n_rows: int) -> bool:
    """Check whether all expected output files exist and have correct row counts."""
    case_id_path = out_dir / "case_id_order.npy"
    if not case_id_path.exists():
        return False
    existing_ids = np.load(case_id_path, allow_pickle=True)
    if len(existing_ids) != n_rows:
        return False
    for name in FEATURE_SPECS:
        feat_path = out_dir / f"{name}_features.npy"
        if not feat_path.exists():
            return False
        arr = np.load(feat_path, mmap_mode="r")
        if arr.shape[0] != n_rows:
            return False
    return True


# ---------------------------------------------------------------------------
# Phase 1: ResNet18 batched GPU extraction
# ---------------------------------------------------------------------------
def _build_artwork_dataset(image_paths: list[str], transform):
    """Build a PyTorch Dataset that loads and transforms images for ResNet18."""
    import torch
    from PIL import Image
    from torch.utils.data import Dataset

    class ArtworkDataset(Dataset):
        def __init__(self, paths: list[str], img_transform) -> None:
            self.paths = paths
            self.transform = img_transform

        def __len__(self) -> int:
            return len(self.paths)

        def __getitem__(self, idx: int) -> tuple[int, torch.Tensor, bool]:
            try:
                img = Image.open(self.paths[idx]).convert("RGB")
                tensor = self.transform(img)
                return idx, tensor, True
            except Exception:
                # Return a dummy zero tensor for failed images
                dummy = torch.zeros(3, 224, 224, dtype=torch.float32)
                return idx, dummy, False

    return ArtworkDataset(image_paths, transform)


def _collate_artwork(batch):
    """Custom collate that separates indices, tensors, and success flags."""
    import torch

    indices, tensors, flags = zip(*batch)
    return list(indices), torch.stack(tensors), list(flags)


def extract_resnet18_batched(
    image_paths: list[str],
    resnet_array: np.ndarray,
    device_str: str | None,
    batch_size: int,
) -> list[int]:
    """Phase 1: Extract ResNet18 features in GPU batches.

    Returns list of indices that failed extraction.
    """
    import torch
    from torch.utils.data import DataLoader

    from preprocessor.resnet18_extractor import ResNet18Config, ResNet18Extractor

    logger.info("Phase 1: Initializing ResNet18 (device=%s)", device_str or "auto")
    extractor = ResNet18Extractor(ResNet18Config(weights="DEFAULT", device=device_str))

    dataset = _build_artwork_dataset(image_paths, extractor._transform)

    # Use fewer DataLoader workers to avoid contention with main process
    dl_workers = min(4, (os.cpu_count() or 2))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=dl_workers,
        pin_memory=(extractor.device.type == "cuda"),
        collate_fn=_collate_artwork,
        persistent_workers=(dl_workers > 0),
    )

    failed = []
    with torch.no_grad():
        for indices, batch_tensor, flags in tqdm(
            loader, desc="Phase 1: ResNet18 (GPU)", unit="batch"
        ):
            batch_tensor = batch_tensor.to(extractor.device)
            logits = extractor._model(batch_tensor).detach().cpu().numpy().astype(np.float32)

            for i, idx in enumerate(indices):
                if flags[i]:
                    resnet_array[idx] = logits[i]
                else:
                    failed.append(idx)

    # Free GPU memory
    del extractor
    torch.cuda.empty_cache()

    logger.info("Phase 1 complete. %d images failed.", len(failed))
    return failed


# ---------------------------------------------------------------------------
# Phase 2: CPU extractors via multiprocessing
# ---------------------------------------------------------------------------

# Module-level globals for worker processes (set by initializer)
_worker_extractors: dict | None = None


def _cpu_extract_worker_init() -> None:
    """Initialize per-worker extractor instances (called once per worker)."""
    from preprocessor.color_histogram_extractor import ColorHistogramExtractor
    from preprocessor.colorfulness_extractor import ColorfulnessExtractor
    from preprocessor.complexity_extractor import ComplexityExtractor
    from preprocessor.gist_extractor import GISTExtractor
    from preprocessor.hog_extractor import HOGExtractor

    global _worker_extractors  # noqa: PLW0603
    _worker_extractors = {
        "gist": GISTExtractor(),
        "hog": HOGExtractor(),
        "color_histogram": ColorHistogramExtractor(),
        "colorfulness": ColorfulnessExtractor(),
        "complexity": ComplexityExtractor(),
    }


def _cpu_extract_one(args: tuple[int, str]) -> tuple[int, dict[str, np.ndarray] | None]:
    """Extract all CPU features for a single image. Runs in worker process."""
    from preprocessor.image_utils import load_rgb_image

    idx, path = args
    try:
        image = load_rgb_image(path)
        results = {}
        for name, ext in _worker_extractors.items():
            results[name] = ext.extract(image).flatten().astype(np.float32)
        return idx, results
    except Exception:
        return idx, None


def extract_cpu_features_parallel(
    image_paths: list[str],
    arrays: dict[str, np.ndarray],
    num_workers: int,
) -> list[int]:
    """Phase 2: Extract CPU features in parallel via multiprocessing.Pool.

    Returns list of indices that failed extraction.
    """
    n = len(image_paths)
    work_items = [(idx, path) for idx, path in enumerate(image_paths)]

    logger.info("Phase 2: CPU extraction with %d workers", num_workers)

    failed = []
    chunksize = max(1, n // (num_workers * 8))
    chunksize = min(chunksize, 64)

    with multiprocessing.Pool(
        processes=num_workers,
        initializer=_cpu_extract_worker_init,
    ) as pool:
        results_iter = pool.imap_unordered(_cpu_extract_one, work_items, chunksize=chunksize)

        for idx, feat_dict in tqdm(results_iter, total=n, desc="Phase 2: CPU features", unit="img"):
            if feat_dict is None:
                failed.append(idx)
            else:
                for name in CPU_FEATURE_NAMES:
                    arrays[name][idx] = feat_dict[name]

    logger.info("Phase 2 complete. %d images failed.", len(failed))
    return failed


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    # Load metadata
    logger.info("Loading metadata from %s", METADATA_CSV)
    df = pd.read_csv(METADATA_CSV, encoding="latin-1")
    n_rows = len(df)
    logger.info("Found %d rows", n_rows)

    # Validate required columns
    if "img_abspath" not in df.columns:
        raise ValueError("Column 'img_abspath' not found in metadata CSV")
    if CASE_ID_COL not in df.columns:
        raise ValueError(f"Column '{CASE_ID_COL}' not found in metadata CSV")

    # Prepare output directory
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    # Resume check
    if args.resume and _all_outputs_exist(FEATURES_DIR, n_rows):
        logger.info("All output files already exist with correct row counts. Skipping.")
        return

    # Build path list and case IDs
    image_paths = df["img_abspath"].astype(str).tolist()
    case_ids = df[CASE_ID_COL].astype(str).tolist()

    # Pre-allocate arrays
    arrays: dict[str, np.ndarray] = {
        name: np.zeros((n_rows, dim), dtype=np.float32)
        for name, dim in FEATURE_SPECS.items()
    }

    # Phase 1: ResNet18 (GPU-batched)
    resnet_failed = extract_resnet18_batched(
        image_paths=image_paths,
        resnet_array=arrays["resnet18"],
        device_str=args.device,
        batch_size=args.batch_size,
    )

    # Phase 2: CPU extractors (multiprocessed)
    cpu_failed = extract_cpu_features_parallel(
        image_paths=image_paths,
        arrays=arrays,
        num_workers=args.num_workers,
    )

    # Merge failure indices
    failed_indices = sorted(set(resnet_failed) | set(cpu_failed))

    # Save outputs
    logger.info("Saving feature arrays to %s", FEATURES_DIR)
    for name in FEATURE_SPECS:
        out_path = FEATURES_DIR / f"{name}_features.npy"
        np.save(out_path, arrays[name])
        logger.info("  %s: shape=%s", out_path.name, arrays[name].shape)

    case_id_arr = np.array(case_ids, dtype=object)
    np.save(FEATURES_DIR / "case_id_order.npy", case_id_arr)
    logger.info("  case_id_order.npy: %d entries", len(case_id_arr))

    if failed_indices:
        logger.warning(
            "%d images failed extraction: %s",
            len(failed_indices),
            failed_indices[:20],
        )
        np.save(FEATURES_DIR / "failed_indices.npy", np.array(failed_indices))

    logger.info("Feature extraction complete.")


if __name__ == "__main__":
    multiprocessing.set_start_method("fork", force=True)
    main()
