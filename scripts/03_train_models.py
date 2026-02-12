#!/usr/bin/env python3
"""XGBoost training, hyperparameter search, and evaluation for all model configurations.

Trains 17 model configurations corresponding to Tables 1, 3, and Figure 2 in
Lee et al. (2024). Outputs saved models, metric JSONs, and prediction arrays.

Usage:
    python scripts/03_train_models.py
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from tqdm import tqdm
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.config import (  # noqa: E402
    FEATURES_DIR,
    LEARNING_RATES,
    MAX_DEPTHS,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class ModelSpec:
    model_id: str
    feature_file: str
    table: str
    market: str | None = None  # None = full dataset


@dataclass
class ModelResult:
    model_id: str
    r2: float
    rmse: float
    best_depth: int | None = None
    best_lr: float | None = None
    best_n_estimators: int | None = None


# ---------------------------------------------------------------------------
# Model specifications
# ---------------------------------------------------------------------------
TABLE1_MODELS: list[ModelSpec] = [
    ModelSpec("visual_all", "visual_full_102.npy", "table1"),
    ModelSpec("visual_color", "visual_color_histogram_pca.npy", "table1"),
    ModelSpec("visual_cnn", "visual_resnet18_pca.npy", "table1"),
    ModelSpec("visual_hog", "visual_hog_pca.npy", "table1"),
    ModelSpec("visual_gist", "visual_gist_pca.npy", "table1"),
    ModelSpec("visual_cf_cx", "visual_cf_cx.npy", "table1"),
]

FIGURE2_MODELS: list[ModelSpec] = [
    ModelSpec("social_no_prof", "social_no_prof.npy", "figure2"),
    ModelSpec("social_with_prof", "social_with_prof.npy", "figure2"),
]

TABLE3_SPECS: list[tuple[str, str, str | None]] = [
    # (model_id_suffix, feature_file, market)
    ("visual", "visual_market_{market}_12.npy", None),
    ("social_no_prof", "social_no_prof.npy", None),
    ("social_with_prof", "social_with_prof.npy", None),
]


def load_masks() -> dict[str, np.ndarray]:
    """Load all pre-computed masks."""
    return {
        "train": np.load(FEATURES_DIR / "train_mask.npy"),
        "test": np.load(FEATURES_DIR / "test_mask.npy"),
        "established": np.load(FEATURES_DIR / "established_mask.npy"),
        "emerging": np.load(FEATURES_DIR / "emerging_mask.npy"),
    }


def sample_validation_set(
    train_indices: np.ndarray,
    test_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split training indices into sub-train and validation sets."""
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(train_indices)
    val_indices = shuffled[:test_size]
    subtrain_indices = shuffled[test_size:]
    return subtrain_indices, val_indices


def grid_search_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model_id: str,
) -> tuple[XGBRegressor, dict[str, float | int]]:
    """Grid search over max_depth x learning_rate with early stopping."""
    best_r2 = -np.inf
    best_params: dict[str, float | int] = {}
    best_model: XGBRegressor | None = None

    combos = [(d, lr) for d in MAX_DEPTHS for lr in LEARNING_RATES]
    pbar = tqdm(combos, desc=f"  Grid search [{model_id}]", leave=False)
    for depth, lr in pbar:
        pbar.set_postfix(depth=depth, lr=lr, best_r2=f"{best_r2:.4f}")
        model = XGBRegressor(
            n_estimators=1000,
            max_depth=depth,
            learning_rate=lr,
            random_state=RANDOM_SEED,
            early_stopping_rounds=50,
            eval_metric="rmse",
            verbosity=0,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        y_pred = model.predict(X_val)
        r2 = r2_score(y_val, y_pred)

        if r2 > best_r2:
            best_r2 = r2
            best_params = {
                "max_depth": depth,
                "learning_rate": lr,
                "n_estimators": model.best_iteration + 1,
            }
            best_model = model

    logger.info(
        "  [%s] Best val R2=%.4f | depth=%d, lr=%.3f, n_est=%d",
        model_id,
        best_r2,
        best_params["max_depth"],
        best_params["learning_rate"],
        best_params["n_estimators"],
    )
    assert best_model is not None
    return best_model, best_params


def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    model_id: str,
) -> ModelResult:
    """Full pipeline: grid search -> retrain on full train -> evaluate on test."""
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Sample validation set from training set (same size as test set)
    subtrain_idx, val_idx = sample_validation_set(
        np.arange(len(X_train)), len(X_test), RANDOM_SEED
    )
    X_subtrain, y_subtrain = X_train[subtrain_idx], y_train[subtrain_idx]
    X_val, y_val = X_train[val_idx], y_train[val_idx]

    # Grid search
    _, best_params = grid_search_xgb(X_subtrain, y_subtrain, X_val, y_val, model_id)

    # Retrain on full training set with best params
    final_model = XGBRegressor(
        n_estimators=int(best_params["n_estimators"]),
        max_depth=int(best_params["max_depth"]),
        learning_rate=float(best_params["learning_rate"]),
        random_state=RANDOM_SEED,
        verbosity=0,
    )
    final_model.fit(X_train, y_train)

    # Evaluate on test set
    y_pred = final_model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    logger.info("  [%s] Test R2=%.4f, RMSE=%.4f", model_id, r2, rmse)

    # Save model and predictions
    model_path = MODELS_DIR / f"{model_id}.json"
    final_model.save_model(str(model_path))

    # Save full-dataset predictions for visualization
    y_pred_all = final_model.predict(X)
    np.save(FEATURES_DIR / f"predictions_{model_id}.npy", y_pred_all)

    return ModelResult(
        model_id=model_id,
        r2=r2,
        rmse=rmse,
        best_depth=int(best_params["max_depth"]),
        best_lr=float(best_params["learning_rate"]),
        best_n_estimators=int(best_params["n_estimators"]),
    )


def compute_baseline_mean(
    y: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
) -> ModelResult:
    """Baseline: predict the mean of training target for all test samples."""
    y_train = y[train_mask]
    y_test = y[test_mask]
    train_mean = y_train.mean()
    y_pred = np.full_like(y_test, train_mean)
    r2 = r2_score(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    logger.info("  [baseline_mean] Test R2=%.4f, RMSE=%.4f", r2, rmse)
    return ModelResult(model_id="baseline_mean", r2=r2, rmse=rmse)


def compute_prof_baseline(
    y: np.ndarray,
    test_mask: np.ndarray,
) -> ModelResult:
    """Professional estimate baseline: arithmetic mean of min and max estimates."""
    prof_pred = np.load(FEATURES_DIR / "prof_baseline_pred.npy")
    y_test = y[test_mask]
    pred_test = prof_pred[test_mask]
    r2 = r2_score(y_test, pred_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred_test)))
    logger.info("  [prof_baseline] Test R2=%.4f, RMSE=%.4f", r2, rmse)
    return ModelResult(model_id="prof_baseline", r2=r2, rmse=rmse)


def save_results(results: list[ModelResult], filename: str) -> None:
    """Save a list of model results to a JSON file."""
    out = {
        r.model_id: {
            "r2": round(r.r2, 4),
            "rmse": round(r.rmse, 4),
            "best_depth": r.best_depth,
            "best_lr": r.best_lr,
            "best_n_estimators": r.best_n_estimators,
        }
        for r in results
    }
    path = METRICS_DIR / filename
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    logger.info("Saved metrics to %s", path)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    masks = load_masks()
    y = np.load(FEATURES_DIR / "y_log10_price.npy")

    # ===================================================================
    # Table 1: Visual feature models (full dataset)
    # ===================================================================
    logger.info("=" * 60)
    logger.info("TABLE 1: Visual feature models")
    logger.info("=" * 60)

    table1_results: list[ModelResult] = []

    # Baseline mean
    table1_results.append(compute_baseline_mean(y, masks["train"], masks["test"]))

    # Visual feature models
    for spec in tqdm(TABLE1_MODELS, desc="Table 1 models"):
        logger.info("Training %s ...", spec.model_id)
        X = np.load(FEATURES_DIR / spec.feature_file)
        result = train_and_evaluate(X, y, masks["train"], masks["test"], spec.model_id)
        table1_results.append(result)

    save_results(table1_results, "table1_results.json")

    # ===================================================================
    # Figure 2: Social feature models (full dataset)
    # ===================================================================
    logger.info("=" * 60)
    logger.info("FIGURE 2: Social feature models")
    logger.info("=" * 60)

    figure2_results: list[ModelResult] = []

    for spec in tqdm(FIGURE2_MODELS, desc="Figure 2 models"):
        logger.info("Training %s ...", spec.model_id)
        X = np.load(FEATURES_DIR / spec.feature_file)
        result = train_and_evaluate(X, y, masks["train"], masks["test"], spec.model_id)
        figure2_results.append(result)

    # Professional estimate baseline
    figure2_results.append(compute_prof_baseline(y, masks["test"]))

    save_results(figure2_results, "figure2_results.json")

    # ===================================================================
    # Table 3: Per-market models
    # ===================================================================
    logger.info("=" * 60)
    logger.info("TABLE 3: Per-market models")
    logger.info("=" * 60)

    table3_results: list[ModelResult] = []

    for market_name in tqdm(["established", "emerging"], desc="Table 3 markets"):
        market_mask = masks[market_name]
        market_train = masks["train"] & market_mask
        market_test = masks["test"] & market_mask

        logger.info("--- Market: %s (train=%d, test=%d) ---",
                     market_name, market_train.sum(), market_test.sum())

        # Baseline mean per market
        result = compute_baseline_mean(y, market_train, market_test)
        result = ModelResult(
            model_id=f"baseline_{market_name}",
            r2=result.r2,
            rmse=result.rmse,
        )
        table3_results.append(result)

        # Visual features (per-market PCA)
        model_id = f"visual_{market_name}"
        logger.info("Training %s ...", model_id)
        X_visual = np.load(FEATURES_DIR / f"visual_market_{market_name}_12.npy")
        result = train_and_evaluate(X_visual, y, market_train, market_test, model_id)
        table3_results.append(result)

        # Social no prof
        model_id = f"social_no_prof_{market_name}"
        logger.info("Training %s ...", model_id)
        X_social = np.load(FEATURES_DIR / "social_no_prof.npy")
        result = train_and_evaluate(X_social, y, market_train, market_test, model_id)
        table3_results.append(result)

        # Social with prof
        model_id = f"social_with_prof_{market_name}"
        logger.info("Training %s ...", model_id)
        X_social_prof = np.load(FEATURES_DIR / "social_with_prof.npy")
        result = train_and_evaluate(X_social_prof, y, market_train, market_test, model_id)
        table3_results.append(result)

    save_results(table3_results, "table3_results.json")

    logger.info("=" * 60)
    logger.info("All model training and evaluation complete.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
