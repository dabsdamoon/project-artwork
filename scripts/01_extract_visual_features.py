#!/usr/bin/env python3
"""Batch visual feature extraction for all 34,200 artwork images.

Reads image paths from the metadata CSV, extracts features using the
preprocessor package, and saves per-type numpy arrays to results/features/.

Usage:
    python scripts/01_extract_visual_features.py
    python scripts/01_extract_visual_features.py --device cuda
    python scripts/01_extract_visual_features.py --device cuda --resume

Runtime: ~3-5 hours CPU, ~1 hour GPU.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# Ensure repo root is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessor import FeatureExtractor  # noqa: E402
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


def parse_args() -> argparse.Namespace:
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
    return parser.parse_args()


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

    # Initialize extractor
    logger.info("Initializing FeatureExtractor (device=%s)", args.device or "auto")
    extractor = FeatureExtractor(resnet_weights="DEFAULT", device=args.device)

    # Pre-allocate arrays
    arrays: dict[str, np.ndarray] = {
        name: np.zeros((n_rows, dim), dtype=np.float32)
        for name, dim in FEATURE_SPECS.items()
    }
    case_ids: list[str] = []
    failed_indices: list[int] = []

    # Extract features
    for idx in tqdm(range(n_rows), desc="Extracting features"):
        row = df.iloc[idx]
        case_id = str(row[CASE_ID_COL])
        img_path = str(row["img_abspath"])
        case_ids.append(case_id)

        try:
            result = extractor.extract_from_path(img_path)
            feat_dict = result.as_dict()
            for name in FEATURE_SPECS:
                arr = feat_dict[name].flatten().astype(np.float32)
                arrays[name][idx] = arr
        except Exception:
            logger.warning("Failed to extract features for idx=%d, case_id=%s", idx, case_id)
            failed_indices.append(idx)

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
        logger.warning("%d images failed extraction: %s", len(failed_indices), failed_indices[:20])
        np.save(FEATURES_DIR / "failed_indices.npy", np.array(failed_indices))

    logger.info("Feature extraction complete.")


if __name__ == "__main__":
    main()
