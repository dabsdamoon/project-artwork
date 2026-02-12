#!/usr/bin/env python3
"""PCA reduction and feature matrix assembly for the artwork price prediction pipeline.

Reads raw visual feature arrays from step 01 and metadata CSV, applies PCA
(fit on training set only), assembles social feature matrices, and saves all
prepared feature matrices and masks to results/features/.

Usage:
    python scripts/02_prepare_features.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.config import (  # noqa: E402
    ARTWORK_COLS,
    ARTIST_COLS,
    CASE_ID_COL,
    FEATURES_DIR,
    MARKET_COLS,
    METADATA_CSV,
    PCA_COMPONENTS_FULL,
    PCA_COMPONENTS_MARKET,
    PROF_ESTIMATE_COLS,
    RANDOM_SEED,
    SOCIAL_NO_PROF,
    SOCIAL_WITH_PROF,
    SPLITS_CSV,
    TARGET_COL,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Visual feature types that go through PCA (high-dimensional)
HIGH_DIM_FEATURES = ["gist", "hog", "color_histogram", "resnet18"]
# Low-dimensional features appended after PCA
LOW_DIM_FEATURES = ["colorfulness", "complexity"]


def load_visual_features() -> dict[str, np.ndarray]:
    """Load all visual feature arrays saved by step 01."""
    features: dict[str, np.ndarray] = {}
    all_types = HIGH_DIM_FEATURES + LOW_DIM_FEATURES
    for name in tqdm(all_types, desc="Loading visual features"):
        path = FEATURES_DIR / f"{name}_features.npy"
        features[name] = np.load(path)
        logger.info("Loaded %s: shape=%s", name, features[name].shape)
    return features


def build_combined_high_dim(features: dict[str, np.ndarray]) -> np.ndarray:
    """Concatenate GIST+HOG+Color+CNN into one high-dim matrix (8971 dims)."""
    parts = [features[name] for name in HIGH_DIM_FEATURES]
    combined = np.concatenate(parts, axis=1).astype(np.float32)
    logger.info("Combined high-dim visual features: shape=%s", combined.shape)
    return combined


def build_low_dim(features: dict[str, np.ndarray]) -> np.ndarray:
    """Stack colorfulness and complexity into (N, 2)."""
    parts = [features[name] for name in LOW_DIM_FEATURES]
    combined = np.concatenate(parts, axis=1).astype(np.float32)
    logger.info("Low-dim features (colorfulness+complexity): shape=%s", combined.shape)
    return combined


def apply_pca(
    data: np.ndarray,
    train_mask: np.ndarray,
    n_components: int,
    label: str,
) -> np.ndarray:
    """Fit PCA on training rows only, transform all rows."""
    # Replace NaN/Inf with 0 for PCA
    clean = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    pca = PCA(n_components=n_components, random_state=RANDOM_SEED)
    pca.fit(clean[train_mask])
    transformed = pca.transform(clean)
    explained = pca.explained_variance_ratio_.sum()
    logger.info(
        "PCA [%s]: %d -> %d components, explained variance=%.4f",
        label,
        data.shape[1],
        n_components,
        explained,
    )
    return transformed.astype(np.float32)


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Load metadata and splits
    # -----------------------------------------------------------------------
    logger.info("Loading metadata and splits")
    df_meta = pd.read_csv(METADATA_CSV, encoding="latin-1")
    df_splits = pd.read_csv(SPLITS_CSV)

    # Merge on case_id
    df = df_meta.merge(df_splits[[CASE_ID_COL, "split", "market_group"]], on=CASE_ID_COL)
    n_total = len(df)
    logger.info("Merged dataset: %d rows", n_total)

    # Verify alignment with visual features
    case_ids_visual = np.load(FEATURES_DIR / "case_id_order.npy", allow_pickle=True)
    assert len(case_ids_visual) == n_total, (
        f"Row count mismatch: visual={len(case_ids_visual)}, metadata={n_total}"
    )
    # Verify case_id alignment
    meta_ids = df[CASE_ID_COL].astype(str).values
    assert np.array_equal(case_ids_visual, meta_ids), "case_id order mismatch"

    # -----------------------------------------------------------------------
    # Masks
    # -----------------------------------------------------------------------
    train_mask = (df["split"] == "train").values
    test_mask = (df["split"] == "test").values
    established_mask = (df["market_group"] == "established").values
    emerging_mask = (df["market_group"] == "emerging").values

    logger.info(
        "Masks: train=%d, test=%d, established=%d, emerging=%d",
        train_mask.sum(),
        test_mask.sum(),
        established_mask.sum(),
        emerging_mask.sum(),
    )

    np.save(FEATURES_DIR / "train_mask.npy", train_mask)
    np.save(FEATURES_DIR / "test_mask.npy", test_mask)
    np.save(FEATURES_DIR / "established_mask.npy", established_mask)
    np.save(FEATURES_DIR / "emerging_mask.npy", emerging_mask)

    # -----------------------------------------------------------------------
    # Target variable
    # -----------------------------------------------------------------------
    y = np.log10(df[TARGET_COL].values).astype(np.float32)
    np.save(FEATURES_DIR / "y_log10_price.npy", y)
    logger.info("Target y: shape=%s, range=[%.2f, %.2f]", y.shape, y.min(), y.max())

    # -----------------------------------------------------------------------
    # Visual features — full dataset PCA
    # -----------------------------------------------------------------------
    vis_features = load_visual_features()
    high_dim = build_combined_high_dim(vis_features)
    low_dim = build_low_dim(vis_features)

    # Full PCA(100) on high-dim, then append low-dim -> 102 dims
    pca_full = apply_pca(high_dim, train_mask, PCA_COMPONENTS_FULL, "full_visual")
    visual_full = np.concatenate([pca_full, low_dim], axis=1)
    np.save(FEATURES_DIR / "visual_full_102.npy", visual_full)
    logger.info("visual_full_102: shape=%s", visual_full.shape)

    # Individual visual feature PCA for Table 1 models
    for feat_name in tqdm(HIGH_DIM_FEATURES, desc="Individual PCA per feature"):
        n_comp = min(PCA_COMPONENTS_FULL, vis_features[feat_name].shape[1])
        pca_individual = apply_pca(
            vis_features[feat_name], train_mask, n_comp, f"individual_{feat_name}"
        )
        np.save(FEATURES_DIR / f"visual_{feat_name}_pca.npy", pca_individual)

    # Colorfulness + complexity (2-dim, no PCA needed)
    np.save(FEATURES_DIR / "visual_cf_cx.npy", low_dim)

    # -----------------------------------------------------------------------
    # Visual features — per-market PCA
    # -----------------------------------------------------------------------
    markets = [("established", established_mask), ("emerging", emerging_mask)]
    for market_name, market_mask in tqdm(markets, desc="Per-market PCA"):
        market_train_mask = train_mask & market_mask
        pca_market = apply_pca(
            high_dim, market_train_mask, PCA_COMPONENTS_MARKET, f"market_{market_name}"
        )
        visual_market = np.concatenate([pca_market, low_dim], axis=1)
        np.save(FEATURES_DIR / f"visual_market_{market_name}_12.npy", visual_market)
        logger.info("visual_market_%s_12: shape=%s", market_name, visual_market.shape)

    # -----------------------------------------------------------------------
    # Social feature matrices
    # -----------------------------------------------------------------------
    def save_social_matrix(cols: list[str], name: str) -> None:
        """Extract columns from dataframe, save as float32 numpy array."""
        missing_cols = [c for c in cols if c not in df.columns]
        if missing_cols:
            logger.warning("Missing columns for %s: %s", name, missing_cols)
        available_cols = [c for c in cols if c in df.columns]
        matrix = df[available_cols].values.astype(np.float32)
        np.save(FEATURES_DIR / f"{name}.npy", matrix)
        logger.info("%s: shape=%s (%d columns)", name, matrix.shape, len(available_cols))

    social_matrices = [
        (SOCIAL_NO_PROF, "social_no_prof"),
        (SOCIAL_WITH_PROF, "social_with_prof"),
        (ARTWORK_COLS, "artwork_features"),
        (ARTIST_COLS, "artist_features"),
        (MARKET_COLS, "market_features"),
        (PROF_ESTIMATE_COLS, "prof_estimate_features"),
    ]
    for cols, name in tqdm(social_matrices, desc="Social feature matrices"):
        save_social_matrix(cols, name)

    # -----------------------------------------------------------------------
    # Professional estimate baseline values
    # -----------------------------------------------------------------------
    est_min = df["estimate_min_usd"].values.astype(np.float64)
    est_max = df["estimate_max_usd"].values.astype(np.float64)
    prof_mean = (est_min + est_max) / 2.0
    prof_baseline_pred = np.log10(np.clip(prof_mean, 1.0, None)).astype(np.float32)
    np.save(FEATURES_DIR / "prof_baseline_pred.npy", prof_baseline_pred)
    logger.info("prof_baseline_pred: shape=%s", prof_baseline_pred.shape)

    # -----------------------------------------------------------------------
    # Save column name lists for interpretability
    # -----------------------------------------------------------------------
    np.save(FEATURES_DIR / "social_no_prof_colnames.npy", np.array(SOCIAL_NO_PROF, dtype=object))
    np.save(FEATURES_DIR / "social_with_prof_colnames.npy", np.array(SOCIAL_WITH_PROF, dtype=object))

    logger.info("Feature preparation complete.")


if __name__ == "__main__":
    main()
