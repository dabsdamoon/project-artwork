#!/usr/bin/env python3
"""End-to-end smoke test on a 500-row sample.

Samples 500 observations (stratified across train/test x market) from the
full metadata, runs every pipeline step, and validates all outputs.
Uses a reduced hyperparameter grid so the whole run finishes in minutes.

Usage:
    python tests/smoke_test.py
    python tests/smoke_test.py --device cuda
    python tests/smoke_test.py --device cuda --batch-size 32 --num-workers 4
    python tests/smoke_test.py --n-samples 200   # even faster
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from tqdm import tqdm
from umap import UMAP
from xgboost import XGBClassifier, XGBRegressor

# ---------------------------------------------------------------------------
# Ensure repo root is importable
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from preprocessor.color_histogram_extractor import ColorHistogramExtractor  # noqa: E402
from preprocessor.colorfulness_extractor import ColorfulnessExtractor  # noqa: E402
from preprocessor.complexity_extractor import ComplexityExtractor  # noqa: E402
from preprocessor.gist_extractor import GISTExtractor  # noqa: E402
from preprocessor.hog_extractor import HOGExtractor  # noqa: E402
from preprocessor.image_utils import load_rgb_image  # noqa: E402
from preprocessor.resnet18_extractor import ResNet18Config, ResNet18Extractor  # noqa: E402
from scripts.config import (  # noqa: E402
    ARTWORK_COLS,
    ARTIST_COLS,
    CASE_ID_COL,
    EDUCATION_COLS,
    ELITE_SCHOOL_COLS,
    GENDER_COLS,
    GENRE_COLS,
    MARKET_COLS,
    PROF_ESTIMATE_COLS,
    SOCIAL_NO_PROF,
    SOCIAL_WITH_PROF,
    TARGET_COL,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Smoke-test overrides (smaller/faster than production)
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
PCA_COMPONENTS_FULL = 50        # reduced from 100
PCA_COMPONENTS_MARKET = 10
SMOKE_MAX_DEPTHS = [4, 6]       # 2 instead of 8
SMOKE_LEARNING_RATES = [0.1, 0.3]  # 2 instead of 6
N_ESTIMATORS_CAP = 200          # cap boosting rounds
EARLY_STOPPING = 20             # faster convergence check

# Feature dimensions from preprocessor
FEATURE_SPECS: dict[str, int] = {
    "gist": 960,
    "hog": 2915,
    "color_histogram": 4096,
    "resnet18": 1000,
    "colorfulness": 1,
    "complexity": 1,
}

HIGH_DIM_FEATURES = ["gist", "hog", "color_histogram", "resnet18"]
LOW_DIM_FEATURES = ["colorfulness", "complexity"]
CPU_FEATURE_NAMES = ("gist", "hog", "color_histogram", "colorfulness", "complexity")

GENRE_NAMES = ["Photography", "Print", "Sculpture", "Painting", "Others"]

CLASSIFICATION_TARGETS = [
    ("gender", GENDER_COLS),
    ("education", EDUCATION_COLS),
    ("elite_school", ELITE_SCHOOL_COLS),
    ("genre", GENRE_COLS),
]


def parse_args() -> argparse.Namespace:
    cpu_count = os.cpu_count() or 2
    default_workers = min(cpu_count - 1, 8)

    parser = argparse.ArgumentParser(description="Smoke test on sampled data.")
    parser.add_argument("--n-samples", type=int, default=500, help="Sample size")
    parser.add_argument("--device", default=None, help="Torch device (cpu/cuda)")
    parser.add_argument("--keep", action="store_true", help="Keep outputs after test")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: results/smoke_test).",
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


# ===================================================================
# Step 0: Sample metadata
# ===================================================================
def sample_metadata(n: int, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified sample ensuring all 4 strata (train/test x established/emerging)."""
    logger.info("=" * 60)
    logger.info("STEP 0: Sampling %d rows from metadata", n)
    logger.info("=" * 60)

    meta_csv = REPO_ROOT / "metadata" / "paper_34200_with_images.csv"
    splits_csv = REPO_ROOT / "metadata" / "paper_34200_splits.csv"

    df_meta = pd.read_csv(meta_csv, encoding="latin-1")
    df_splits = pd.read_csv(splits_csv)
    df = df_meta.merge(df_splits[[CASE_ID_COL, "split", "market_group"]], on=CASE_ID_COL)

    # Stratified sample: proportional across split x market_group
    stratum = df["split"].str.cat(df["market_group"], sep="_")
    pieces: list[pd.DataFrame] = []
    for key, grp in df.groupby(stratum):
        k = max(1, int(len(grp) / len(df) * n))
        pieces.append(grp.sample(n=k, random_state=RANDOM_SEED))
    sampled = pd.concat(pieces).head(n).reset_index(drop=True)

    logger.info("Sampled %d rows", len(sampled))
    for s in ["train", "test"]:
        for m in ["established", "emerging"]:
            cnt = ((sampled["split"] == s) & (sampled["market_group"] == m)).sum()
            logger.info("  %s / %s: %d", s, m, cnt)

    # Write sampled CSVs
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_cols = [c for c in df_meta.columns if c in sampled.columns]
    sampled[meta_cols].to_csv(out_dir / "sampled_metadata.csv", index=False)

    split_cols = [CASE_ID_COL, "split", "market_group"]
    sampled[split_cols].to_csv(out_dir / "sampled_splits.csv", index=False)

    return sampled, df_splits


# ===================================================================
# Step 1: Extract visual features (two-phase parallel)
# ===================================================================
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
                dummy = torch.zeros(3, 224, 224, dtype=torch.float32)
                return idx, dummy, False

    return ArtworkDataset(image_paths, transform)


def _collate_artwork(batch):
    """Custom collate that separates indices, tensors, and success flags."""
    import torch

    indices, tensors, flags = zip(*batch)
    return list(indices), torch.stack(tensors), list(flags)


def _extract_resnet18_batched(
    image_paths: list[str],
    resnet_array: np.ndarray,
    device_str: str | None,
    batch_size: int,
) -> list[int]:
    """Phase 1: Extract ResNet18 features in GPU batches."""
    import torch
    from torch.utils.data import DataLoader

    logger.info("Phase 1: Initializing ResNet18 (device=%s)", device_str or "auto")
    extractor = ResNet18Extractor(ResNet18Config(weights="DEFAULT", device=device_str))

    dataset = _build_artwork_dataset(image_paths, extractor._transform)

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

    del extractor
    torch.cuda.empty_cache()

    logger.info("Phase 1 complete. %d images failed.", len(failed))
    return failed


# Module-level globals for worker processes (set by initializer)
_worker_extractors: dict | None = None


def _cpu_extract_worker_init() -> None:
    """Initialize per-worker extractor instances (called once per worker)."""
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
    idx, path = args
    try:
        image = load_rgb_image(path)
        results = {}
        for name, ext in _worker_extractors.items():
            results[name] = ext.extract(image).flatten().astype(np.float32)
        return idx, results
    except Exception:
        return idx, None


def _extract_cpu_features_parallel(
    image_paths: list[str],
    arrays: dict[str, np.ndarray],
    num_workers: int,
) -> list[int]:
    """Phase 2: Extract CPU features in parallel via multiprocessing.Pool."""
    n = len(image_paths)
    work_items = list(enumerate(image_paths))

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


def extract_features(
    df: pd.DataFrame,
    features_dir: Path,
    device: str | None,
    batch_size: int,
    num_workers: int,
) -> None:
    logger.info("=" * 60)
    logger.info("STEP 1: Extracting visual features (%d images)", len(df))
    logger.info("=" * 60)

    features_dir.mkdir(parents=True, exist_ok=True)
    n = len(df)
    image_paths = df["img_abspath"].astype(str).tolist()

    arrays: dict[str, np.ndarray] = {
        name: np.zeros((n, dim), dtype=np.float32)
        for name, dim in FEATURE_SPECS.items()
    }

    # Phase 1: ResNet18 (GPU-batched)
    resnet_failed = _extract_resnet18_batched(
        image_paths, arrays["resnet18"], device, batch_size,
    )

    # Phase 2: CPU extractors (multiprocessed)
    cpu_failed = _extract_cpu_features_parallel(
        image_paths, arrays, num_workers,
    )

    failed = sorted(set(resnet_failed) | set(cpu_failed))

    for name in FEATURE_SPECS:
        np.save(features_dir / f"{name}_features.npy", arrays[name])

    case_ids = df[CASE_ID_COL].astype(str).tolist()
    np.save(features_dir / "case_id_order.npy", np.array(case_ids, dtype=object))

    logger.info("Extracted features: %d OK, %d failed", n - len(failed), len(failed))


# ===================================================================
# Step 2: Prepare features (PCA + matrices)
# ===================================================================
def apply_pca(
    data: np.ndarray,
    train_mask: np.ndarray,
    n_components: int,
    label: str,
) -> np.ndarray:
    clean = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    n_train = train_mask.sum()
    n_comp = min(n_components, n_train - 1, data.shape[1])
    if n_comp < 1:
        logger.warning("PCA [%s]: too few training samples (%d), returning zeros", label, n_train)
        return np.zeros((data.shape[0], n_components), dtype=np.float32)
    pca = PCA(n_components=n_comp, random_state=RANDOM_SEED)
    pca.fit(clean[train_mask])
    transformed = pca.transform(clean)
    logger.info(
        "PCA [%s]: %d -> %d components, explained=%.3f",
        label, data.shape[1], n_comp, pca.explained_variance_ratio_.sum(),
    )
    return transformed.astype(np.float32)


def prepare_features(df: pd.DataFrame, features_dir: Path) -> None:
    logger.info("=" * 60)
    logger.info("STEP 2: Preparing feature matrices")
    logger.info("=" * 60)

    n = len(df)

    # Masks
    train_mask = (df["split"] == "train").values
    test_mask = (df["split"] == "test").values
    established_mask = (df["market_group"] == "established").values
    emerging_mask = (df["market_group"] == "emerging").values

    np.save(features_dir / "train_mask.npy", train_mask)
    np.save(features_dir / "test_mask.npy", test_mask)
    np.save(features_dir / "established_mask.npy", established_mask)
    np.save(features_dir / "emerging_mask.npy", emerging_mask)

    # Target
    y = np.log10(df[TARGET_COL].values).astype(np.float32)
    np.save(features_dir / "y_log10_price.npy", y)
    logger.info("Target y: range=[%.2f, %.2f]", y.min(), y.max())

    # Load raw visual features
    vis = {
        name: np.load(features_dir / f"{name}_features.npy")
        for name in HIGH_DIM_FEATURES + LOW_DIM_FEATURES
    }

    # High-dim concat (8971 dims)
    high_dim = np.concatenate([vis[n] for n in HIGH_DIM_FEATURES], axis=1).astype(np.float32)
    low_dim = np.concatenate([vis[n] for n in LOW_DIM_FEATURES], axis=1).astype(np.float32)

    # Full visual PCA + append low-dim
    pca_full = apply_pca(high_dim, train_mask, PCA_COMPONENTS_FULL, "full_visual")
    visual_full = np.concatenate([pca_full, low_dim], axis=1)
    np.save(features_dir / "visual_full_102.npy", visual_full)
    logger.info("visual_full: shape=%s", visual_full.shape)

    # Individual visual feature PCA (for Table 1)
    for feat_name in HIGH_DIM_FEATURES:
        n_comp = min(PCA_COMPONENTS_FULL, vis[feat_name].shape[1])
        pca_ind = apply_pca(vis[feat_name], train_mask, n_comp, f"ind_{feat_name}")
        np.save(features_dir / f"visual_{feat_name}_pca.npy", pca_ind)

    np.save(features_dir / "visual_cf_cx.npy", low_dim)

    # Per-market PCA
    for mname, mmask in [("established", established_mask), ("emerging", emerging_mask)]:
        market_train = train_mask & mmask
        pca_m = apply_pca(high_dim, market_train, PCA_COMPONENTS_MARKET, f"market_{mname}")
        vis_m = np.concatenate([pca_m, low_dim], axis=1)
        np.save(features_dir / f"visual_market_{mname}_12.npy", vis_m)

    # Social feature matrices
    def save_social(cols: list[str], name: str) -> None:
        available = [c for c in cols if c in df.columns]
        matrix = df[available].values.astype(np.float32)
        np.save(features_dir / f"{name}.npy", matrix)
        logger.info("%s: shape=%s", name, matrix.shape)

    save_social(SOCIAL_NO_PROF, "social_no_prof")
    save_social(SOCIAL_WITH_PROF, "social_with_prof")

    # Prof estimate baseline
    est_min = df["estimate_min_usd"].values.astype(np.float64)
    est_max = df["estimate_max_usd"].values.astype(np.float64)
    prof_mean = (est_min + est_max) / 2.0
    prof_pred = np.log10(np.clip(prof_mean, 1.0, None)).astype(np.float32)
    np.save(features_dir / "prof_baseline_pred.npy", prof_pred)

    # Column name arrays for figures
    np.save(features_dir / "social_no_prof_colnames.npy", np.array(SOCIAL_NO_PROF, dtype=object))
    np.save(features_dir / "social_with_prof_colnames.npy", np.array(SOCIAL_WITH_PROF, dtype=object))

    logger.info("Feature preparation complete.")


# ===================================================================
# Step 3: Train models
# ===================================================================
def grid_search_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model_id: str,
    xgb_device: str = "cpu",
) -> dict[str, float | int]:
    best_r2 = -np.inf
    best_params: dict[str, float | int] = {}

    for depth in SMOKE_MAX_DEPTHS:
        for lr in SMOKE_LEARNING_RATES:
            model = XGBRegressor(
                n_estimators=N_ESTIMATORS_CAP,
                max_depth=depth,
                learning_rate=lr,
                random_state=RANDOM_SEED,
                early_stopping_rounds=EARLY_STOPPING,
                eval_metric="rmse",
                verbosity=0,
                n_jobs=-1,
                device=xgb_device,
            )
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            y_pred = model.predict(X_val)
            r2 = r2_score(y_val, y_pred)
            if r2 > best_r2:
                best_r2 = r2
                best_params = {
                    "max_depth": depth,
                    "learning_rate": lr,
                    "n_estimators": model.best_iteration + 1,
                }

    logger.info("  [%s] best val R2=%.4f, params=%s", model_id, best_r2, best_params)
    return best_params


def train_single_model(
    X: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    model_id: str,
    models_dir: Path,
    features_dir: Path,
    xgb_device: str = "cpu",
) -> dict:
    """Grid search -> retrain -> evaluate. Returns result dict."""
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Validation split from training set
    rng = np.random.RandomState(RANDOM_SEED)
    n_val = min(len(X_test), len(X_train) // 3)
    if n_val < 5:
        n_val = max(5, len(X_train) // 4)
    perm = rng.permutation(len(X_train))
    val_idx = perm[:n_val]
    sub_idx = perm[n_val:]

    params = grid_search_xgb(
        X_train[sub_idx], y_train[sub_idx],
        X_train[val_idx], y_train[val_idx],
        model_id,
        xgb_device=xgb_device,
    )

    final = XGBRegressor(
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]),
        learning_rate=float(params["learning_rate"]),
        random_state=RANDOM_SEED,
        verbosity=0,
        n_jobs=-1,
        device=xgb_device,
    )
    final.fit(X_train, y_train)
    y_pred = final.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    final.save_model(str(models_dir / f"{model_id}.json"))
    np.save(features_dir / f"predictions_{model_id}.npy", final.predict(X))

    logger.info("  [%s] Test R2=%.4f, RMSE=%.4f", model_id, r2, rmse)
    return {"r2": round(r2, 4), "rmse": round(rmse, 4), **params}


def train_models(features_dir: Path, models_dir: Path, metrics_dir: Path, xgb_device: str = "cpu") -> None:
    logger.info("=" * 60)
    logger.info("STEP 3: Training models")
    logger.info("=" * 60)

    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    y = np.load(features_dir / "y_log10_price.npy")
    train_mask = np.load(features_dir / "train_mask.npy")
    test_mask = np.load(features_dir / "test_mask.npy")
    established_mask = np.load(features_dir / "established_mask.npy")
    emerging_mask = np.load(features_dir / "emerging_mask.npy")

    # --- Table 1: Visual models ---
    logger.info("--- Table 1: Visual models ---")
    table1: dict = {}

    # Baseline mean
    train_mean = y[train_mask].mean()
    y_pred_base = np.full(test_mask.sum(), train_mean)
    table1["baseline_mean"] = {
        "r2": round(r2_score(y[test_mask], y_pred_base), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y[test_mask], y_pred_base))), 4),
    }

    visual_models = [
        ("visual_all", "visual_full_102.npy"),
        ("visual_color", "visual_color_histogram_pca.npy"),
        ("visual_cnn", "visual_resnet18_pca.npy"),
        ("visual_hog", "visual_hog_pca.npy"),
        ("visual_gist", "visual_gist_pca.npy"),
        ("visual_cf_cx", "visual_cf_cx.npy"),
    ]
    for mid, ffile in visual_models:
        X = np.load(features_dir / ffile)
        table1[mid] = train_single_model(
            X, y, train_mask, test_mask, mid, models_dir, features_dir,
            xgb_device=xgb_device,
        )

    with open(metrics_dir / "table1_results.json", "w") as f:
        json.dump(table1, f, indent=2)

    # --- Figure 2: Social models ---
    logger.info("--- Figure 2: Social models ---")
    fig2: dict = {}

    for mid, ffile in [("social_no_prof", "social_no_prof.npy"),
                        ("social_with_prof", "social_with_prof.npy")]:
        X = np.load(features_dir / ffile)
        fig2[mid] = train_single_model(
            X, y, train_mask, test_mask, mid, models_dir, features_dir,
            xgb_device=xgb_device,
        )

    # Prof baseline
    prof_pred = np.load(features_dir / "prof_baseline_pred.npy")
    fig2["prof_baseline"] = {
        "r2": round(r2_score(y[test_mask], prof_pred[test_mask]), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y[test_mask], prof_pred[test_mask]))), 4),
    }

    with open(metrics_dir / "figure2_results.json", "w") as f:
        json.dump(fig2, f, indent=2)

    # --- Table 3: Per-market models ---
    logger.info("--- Table 3: Per-market models ---")
    table3: dict = {}

    for mname, mmask in [("established", established_mask), ("emerging", emerging_mask)]:
        m_train = train_mask & mmask
        m_test = test_mask & mmask
        n_train, n_test = m_train.sum(), m_test.sum()
        logger.info("Market %s: train=%d, test=%d", mname, n_train, n_test)

        if n_test < 2 or n_train < 10:
            logger.warning("Skipping %s — too few samples", mname)
            continue

        # Baseline
        tmean = y[m_train].mean()
        ypb = np.full(m_test.sum(), tmean)
        table3[f"baseline_{mname}"] = {
            "r2": round(r2_score(y[m_test], ypb), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y[m_test], ypb))), 4),
        }

        # Visual
        X_vis = np.load(features_dir / f"visual_market_{mname}_12.npy")
        table3[f"visual_{mname}"] = train_single_model(
            X_vis, y, m_train, m_test, f"visual_{mname}", models_dir, features_dir,
            xgb_device=xgb_device,
        )

        # Social no prof
        X_soc = np.load(features_dir / "social_no_prof.npy")
        table3[f"social_no_prof_{mname}"] = train_single_model(
            X_soc, y, m_train, m_test, f"social_no_prof_{mname}", models_dir, features_dir,
            xgb_device=xgb_device,
        )

        # Social with prof
        X_sp = np.load(features_dir / "social_with_prof.npy")
        table3[f"social_with_prof_{mname}"] = train_single_model(
            X_sp, y, m_train, m_test, f"social_with_prof_{mname}", models_dir, features_dir,
            xgb_device=xgb_device,
        )

    with open(metrics_dir / "table3_results.json", "w") as f:
        json.dump(table3, f, indent=2)

    logger.info("Model training complete.")


# ===================================================================
# Step 4: Classification (Table 2)
# ===================================================================
def classify_metadata(df: pd.DataFrame, features_dir: Path, metrics_dir: Path, xgb_device: str = "cpu") -> None:
    logger.info("=" * 60)
    logger.info("STEP 4: Classification (Table 2)")
    logger.info("=" * 60)

    X = np.load(features_dir / "visual_full_102.npy")
    train_mask = np.load(features_dir / "train_mask.npy")
    test_mask = np.load(features_dir / "test_mask.npy")
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]

    results: dict = {}
    for target_name, target_cols in CLASSIFICATION_TARGETS:
        y_raw = df[target_cols].values.argmax(axis=1)
        # Relabel to contiguous 0..n-1 (some classes may be absent in sample)
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y = le.fit_transform(y_raw)

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        dummy = DummyClassifier(strategy="most_frequent", random_state=RANDOM_SEED)
        dummy.fit(X_train, y_train)
        dummy_acc = accuracy_score(y_test, dummy.predict(X_test))

        n_classes = len(np.unique(y_train))
        clf = XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            random_state=RANDOM_SEED, eval_metric="mlogloss", verbosity=0,
            num_class=n_classes if n_classes > 2 else None,
            n_jobs=-1,
            device=xgb_device,
        )
        clf.fit(X_train, y_train)
        xgb_acc = accuracy_score(y_test, clf.predict(X_test))

        results[target_name] = {
            "dummy_accuracy": round(dummy_acc, 4),
            "xgb_accuracy": round(xgb_acc, 4),
            "improvement": round(xgb_acc - dummy_acc, 4),
        }
        logger.info("  %s: dummy=%.3f, xgb=%.3f", target_name, dummy_acc, xgb_acc)

    with open(metrics_dir / "table2_results.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Classification complete.")


# ===================================================================
# Step 5: Generate figures
# ===================================================================
def generate_figures(
    df: pd.DataFrame,
    features_dir: Path,
    models_dir: Path,
    figures_dir: Path,
) -> None:
    logger.info("=" * 60)
    logger.info("STEP 5: Generating figures")
    logger.info("=" * 60)

    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.0)

    y = np.load(features_dir / "y_log10_price.npy")
    test_mask = np.load(features_dir / "test_mask.npy")
    established_mask = np.load(features_dir / "established_mask.npy")
    emerging_mask = np.load(features_dir / "emerging_mask.npy")

    scatter_kw = dict(alpha=0.4, s=10, edgecolors="none")

    # --- Figure 1a: UMAP ---
    logger.info("Figure 1a: UMAP")
    X_vis = np.load(features_dir / "visual_full_102.npy")
    genre_labels = df[GENRE_COLS].values.argmax(axis=1)
    reducer = UMAP(n_components=2, random_state=RANDOM_SEED, n_neighbors=15, min_dist=0.1, n_jobs=-1)
    embedding = reducer.fit_transform(X_vis)

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, gname in enumerate(GENRE_NAMES):
        mask = genre_labels == i
        ax.scatter(embedding[mask, 0], embedding[mask, 1], label=gname, alpha=0.4, s=8)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("UMAP of Visual Features by Genre (smoke test)")
    ax.legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(figures_dir / "figure_1a_umap.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: Social scatter plots ---
    logger.info("Figure 2: Social scatter plots")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (mid, title) in zip(axes, [
        ("social_no_prof", "Social (no est.)"),
        ("social_with_prof", "Social (with est.)"),
        ("prof_baseline", "Prof. estimate"),
    ]):
        pred_path = features_dir / f"predictions_{mid}.npy"
        if not pred_path.exists():
            pred_path = features_dir / "prof_baseline_pred.npy"
        yp = np.load(pred_path)
        yt, yp_t = y[test_mask], yp[test_mask]
        r2 = r2_score(yt, yp_t)
        ax.scatter(yt, yp_t, **scatter_kw, color="steelblue")
        ax.plot([1, 7], [1, 7], "r--", lw=1)
        ax.set(xlabel="Actual", ylabel="Predicted", title=f"{title}\nR²={r2:.3f}")
    fig.tight_layout()
    fig.savefig(figures_dir / "figure_2_social_scatter.png", dpi=150)
    plt.close(fig)

    # --- Figure 3: Feature importance ---
    logger.info("Figure 3: Feature importance")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, (mid, title, cn_file) in zip(axes, [
        ("social_no_prof", "Social (no est.)", "social_no_prof_colnames.npy"),
        ("social_with_prof", "Social (with est.)", "social_with_prof_colnames.npy"),
    ]):
        mp = models_dir / f"{mid}.json"
        if not mp.exists():
            continue
        model = XGBRegressor()
        model.load_model(str(mp))
        colnames = np.load(features_dir / cn_file, allow_pickle=True)
        imp = model.feature_importances_
        k = min(20, len(imp))
        top = np.argsort(imp)[-k:]
        ax.barh(range(k), imp[top], color="steelblue")
        ax.set_yticks(range(k))
        ax.set_yticklabels(colnames[top], fontsize=7)
        ax.set_xlabel("Importance (Gain)")
        ax.set_title(f"{title} Top-{k}")
    fig.tight_layout()
    fig.savefig(figures_dir / "figure_3_feature_importance.png", dpi=150)
    plt.close(fig)

    # --- Figure 4: Market scatter grid ---
    logger.info("Figure 4: Market scatter grid")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ci, (msuf, ctitle) in enumerate([
        ("visual", "Visual"), ("social_no_prof", "Social"), ("social_with_prof", "Social+Est")
    ]):
        for ri, (mn, mm) in enumerate([("established", established_mask), ("emerging", emerging_mask)]):
            ax = axes[ri, ci]
            mid = f"{msuf}_{mn}"
            pp = features_dir / f"predictions_{mid}.npy"
            if not pp.exists():
                ax.set_title(f"{mid} (missing)")
                continue
            yp = np.load(pp)
            cm = test_mask & mm
            if cm.sum() < 2:
                ax.set_title(f"{mid} (no data)")
                continue
            yt, ypt = y[cm], yp[cm]
            r2 = r2_score(yt, ypt)
            ax.scatter(yt, ypt, **scatter_kw, color="steelblue")
            ax.plot([1, 7], [1, 7], "r--", lw=1)
            ax.set_title(f"{mn.capitalize()} - {ctitle}\nR²={r2:.3f}")
    fig.tight_layout()
    fig.savefig(figures_dir / "figure_4_market_scatter.png", dpi=150)
    plt.close(fig)

    # --- SHAP plots ---
    logger.info("SHAP plots")
    for mid, cn_file in [
        ("social_no_prof", "social_no_prof_colnames.npy"),
        ("social_with_prof", "social_with_prof_colnames.npy"),
    ]:
        mp = models_dir / f"{mid}.json"
        if not mp.exists():
            continue
        model = XGBRegressor()
        model.load_model(str(mp))
        colnames = np.load(features_dir / cn_file, allow_pickle=True)
        X_feat = np.load(features_dir / f"{mid}.npy")
        X_test = X_feat[test_mask]
        # Use all test samples (small in smoke test)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_values, X_test, feature_names=list(colnames),
            show=False, max_display=20,
        )
        plt.title(f"SHAP: {mid} (smoke test)")
        plt.tight_layout()
        plt.savefig(figures_dir / f"shap_{mid}.png", dpi=150, bbox_inches="tight")
        plt.close("all")

    logger.info("Figure generation complete.")


# ===================================================================
# Step 6: Validate outputs
# ===================================================================
def validate_outputs(
    n_samples: int,
    features_dir: Path,
    models_dir: Path,
    metrics_dir: Path,
    figures_dir: Path,
) -> bool:
    logger.info("=" * 60)
    logger.info("STEP 6: Validating outputs")
    logger.info("=" * 60)

    errors: list[str] = []

    # --- Feature arrays ---
    for name, dim in FEATURE_SPECS.items():
        p = features_dir / f"{name}_features.npy"
        if not p.exists():
            errors.append(f"Missing: {p.name}")
            continue
        arr = np.load(p)
        if arr.shape != (n_samples, dim):
            errors.append(f"{p.name}: expected ({n_samples},{dim}), got {arr.shape}")

    # --- Masks ---
    for mf in ["train_mask", "test_mask", "established_mask", "emerging_mask"]:
        p = features_dir / f"{mf}.npy"
        if not p.exists():
            errors.append(f"Missing: {mf}.npy")
        else:
            arr = np.load(p)
            if len(arr) != n_samples:
                errors.append(f"{mf}: length {len(arr)} != {n_samples}")

    # --- Prepared feature matrices ---
    for ff in ["visual_full_102.npy", "visual_cf_cx.npy",
                "social_no_prof.npy", "social_with_prof.npy",
                "y_log10_price.npy", "prof_baseline_pred.npy"]:
        p = features_dir / ff
        if not p.exists():
            errors.append(f"Missing: {ff}")
        else:
            arr = np.load(p)
            if arr.shape[0] != n_samples:
                errors.append(f"{ff}: row count {arr.shape[0]} != {n_samples}")

    # --- Metric JSONs ---
    for mf in ["table1_results.json", "figure2_results.json",
                "table3_results.json", "table2_results.json"]:
        p = metrics_dir / mf
        if not p.exists():
            errors.append(f"Missing metric: {mf}")
        else:
            with open(p) as f:
                data = json.load(f)
            if not data:
                errors.append(f"Empty metric: {mf}")
            logger.info("  %s: %d entries", mf, len(data))

    # --- Models ---
    expected_models = ["social_no_prof", "social_with_prof", "visual_all"]
    for mid in expected_models:
        p = models_dir / f"{mid}.json"
        if not p.exists():
            errors.append(f"Missing model: {mid}.json")

    # --- Figures ---
    expected_figs = [
        "figure_1a_umap.png", "figure_2_social_scatter.png",
        "figure_3_feature_importance.png", "figure_4_market_scatter.png",
    ]
    for ff in expected_figs:
        p = figures_dir / ff
        if not p.exists():
            errors.append(f"Missing figure: {ff}")

    # SHAP
    for mid in ["social_no_prof", "social_with_prof"]:
        p = figures_dir / f"shap_{mid}.png"
        if not p.exists():
            errors.append(f"Missing SHAP: shap_{mid}.png")

    # --- Report ---
    if errors:
        logger.error("VALIDATION FAILED — %d issues:", len(errors))
        for e in errors:
            logger.error("  - %s", e)
        return False

    logger.info("VALIDATION PASSED — all outputs correct.")
    return True


# ===================================================================
# Main
# ===================================================================
def main() -> None:
    args = parse_args()
    n = args.n_samples
    t0 = time.time()

    # Test workspace
    smoke_dir = Path(args.output_dir) if args.output_dir else REPO_ROOT / "results" / "smoke_test"
    features_dir = smoke_dir / "features"
    models_dir = smoke_dir / "models"
    metrics_dir = smoke_dir / "metrics"
    figures_dir = smoke_dir / "figures"

    # Clean previous run
    if smoke_dir.exists() and not args.keep:
        shutil.rmtree(smoke_dir)

    # Step 0: Sample
    df_sampled, _ = sample_metadata(n, smoke_dir)
    actual_n = len(df_sampled)

    # Resolve XGBoost device: "cuda" if user passed --device cuda, else "cpu"
    xgb_device = "cuda" if args.device and "cuda" in args.device else "cpu"

    # Step 1: Extract features (two-phase parallel)
    extract_features(df_sampled, features_dir, args.device, args.batch_size, args.num_workers)

    # Step 2: Prepare features
    prepare_features(df_sampled, features_dir)

    # Step 3: Train models (GPU-accelerated XGBoost + n_jobs=-1)
    train_models(features_dir, models_dir, metrics_dir, xgb_device=xgb_device)

    # Step 4: Classification (GPU-accelerated XGBoost + n_jobs=-1)
    classify_metadata(df_sampled, features_dir, metrics_dir, xgb_device=xgb_device)

    # Step 5: Figures
    generate_figures(df_sampled, features_dir, models_dir, figures_dir)

    # Step 6: Validate
    ok = validate_outputs(actual_n, features_dir, models_dir, metrics_dir, figures_dir)

    elapsed = time.time() - t0
    logger.info("=" * 60)
    if ok:
        logger.info("SMOKE TEST PASSED in %.1f seconds (%.1f min)", elapsed, elapsed / 60)
    else:
        logger.error("SMOKE TEST FAILED in %.1f seconds", elapsed)
        sys.exit(1)
    logger.info("=" * 60)

    if not args.keep:
        logger.info("Results saved at %s (use --keep to preserve)", smoke_dir)


if __name__ == "__main__":
    multiprocessing.set_start_method("fork", force=True)
    main()
