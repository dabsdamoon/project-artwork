#!/usr/bin/env python3
"""Generate all paper figures and SHAP plots.

Produces:
- Figure 1a: UMAP of visual features colored by genre
- Figure 2 (A,B,C): Predicted vs actual scatter plots for social models
- Figure 3 (A,B,C): Top-20 feature importance bar charts
- Figure 4 (A-F): 2x3 grid of market-segment scatter plots
- SHAP summary plots for social models

Usage:
    python scripts/05_generate_figures.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import r2_score
from tqdm import tqdm
from umap import UMAP
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.config import (  # noqa: E402
    CASE_ID_COL,
    FEATURES_DIR,
    FIGURES_DIR,
    GENRE_COLS,
    METADATA_CSV,
    MODELS_DIR,
    RANDOM_SEED,
    SPLITS_CSV,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Plot style
sns.set_theme(style="whitegrid", font_scale=1.1)
SCATTER_KWARGS = dict(alpha=0.15, s=4, edgecolors="none")
GENRE_NAMES = ["Photography", "Print", "Sculpture", "Painting", "Others"]


def load_common_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load y, masks, and merged metadata."""
    y = np.load(FEATURES_DIR / "y_log10_price.npy")
    train_mask = np.load(FEATURES_DIR / "train_mask.npy")
    test_mask = np.load(FEATURES_DIR / "test_mask.npy")

    df_meta = pd.read_csv(METADATA_CSV, encoding="latin-1")
    df_splits = pd.read_csv(SPLITS_CSV)
    df = df_meta.merge(df_splits[[CASE_ID_COL, "split", "market_group"]], on=CASE_ID_COL)
    return y, train_mask, test_mask, df


# -----------------------------------------------------------------------
# Figure 1a: UMAP of visual features
# -----------------------------------------------------------------------
def figure_1a(df: pd.DataFrame) -> None:
    logger.info("Generating Figure 1a: UMAP of visual features")
    X_visual = np.load(FEATURES_DIR / "visual_full_102.npy")

    # Genre labels via argmax
    genre_labels = df[GENRE_COLS].values.argmax(axis=1)

    # UMAP reduction
    reducer = UMAP(n_components=2, random_state=RANDOM_SEED, n_neighbors=15, min_dist=0.1)
    embedding = reducer.fit_transform(X_visual)

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(GENRE_NAMES):
        mask = genre_labels == i
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            label=name,
            alpha=0.3,
            s=3,
            edgecolors="none",
        )
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("UMAP of Visual Features by Genre")
    ax.legend(markerscale=4, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figure_1a_umap.png", dpi=200)
    plt.close(fig)
    logger.info("  Saved figure_1a_umap.png")


# -----------------------------------------------------------------------
# Figure 2: Predicted vs actual scatter plots
# -----------------------------------------------------------------------
def figure_2(y: np.ndarray, test_mask: np.ndarray) -> None:
    logger.info("Generating Figure 2: Social model scatter plots")

    models_info = [
        ("social_no_prof", "Social (no estimates)"),
        ("social_with_prof", "Social (with estimates)"),
        ("prof_baseline", "Professional estimate baseline"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, (model_id, title) in zip(axes, models_info):
        pred_path = FEATURES_DIR / f"predictions_{model_id}.npy"
        if not pred_path.exists():
            # For prof_baseline, use the precomputed predictions
            pred_path = FEATURES_DIR / "prof_baseline_pred.npy"

        y_pred_all = np.load(pred_path)
        y_test = y[test_mask]
        y_pred_test = y_pred_all[test_mask]
        r2 = r2_score(y_test, y_pred_test)

        ax.scatter(y_test, y_pred_test, **SCATTER_KWARGS, color="steelblue")
        # Diagonal reference line
        lims = [min(y_test.min(), y_pred_test.min()), max(y_test.max(), y_pred_test.max())]
        ax.plot(lims, lims, "r--", linewidth=1, alpha=0.7)
        ax.set_xlabel("Actual log10(price)")
        ax.set_ylabel("Predicted log10(price)")
        ax.set_title(f"{title}\nR² = {r2:.3f}")
        ax.set_xlim(1, 7)
        ax.set_ylim(1, 7)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figure_2_social_scatter.png", dpi=200)
    plt.close(fig)
    logger.info("  Saved figure_2_social_scatter.png")


# -----------------------------------------------------------------------
# Figure 3: Feature importance bar charts
# -----------------------------------------------------------------------
def figure_3() -> None:
    logger.info("Generating Figure 3: Feature importance bar charts")

    models_info = [
        ("social_no_prof", "Social (no estimates)", "social_no_prof_colnames.npy"),
        ("social_with_prof", "Social (with estimates)", "social_with_prof_colnames.npy"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    for ax, (model_id, title, colnames_file) in zip(axes, models_info):
        model_path = MODELS_DIR / f"{model_id}.json"
        if not model_path.exists():
            logger.warning("Model %s not found, skipping", model_path)
            continue

        model = XGBRegressor()
        model.load_model(str(model_path))
        colnames = np.load(FEATURES_DIR / colnames_file, allow_pickle=True)

        # Information gain importance
        importance = model.feature_importances_
        top_k = 20
        top_idx = np.argsort(importance)[-top_k:]
        top_names = colnames[top_idx]
        top_values = importance[top_idx]

        ax.barh(range(top_k), top_values, color="steelblue")
        ax.set_yticks(range(top_k))
        ax.set_yticklabels(top_names, fontsize=8)
        ax.set_xlabel("Feature Importance (Gain)")
        ax.set_title(f"{title}\nTop-{top_k} Features")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figure_3_feature_importance.png", dpi=200)
    plt.close(fig)
    logger.info("  Saved figure_3_feature_importance.png")


# -----------------------------------------------------------------------
# Figure 4: Market-segment scatter plots (2x3 grid)
# -----------------------------------------------------------------------
def figure_4(y: np.ndarray) -> None:
    logger.info("Generating Figure 4: Market-segment scatter plots")

    established_mask = np.load(FEATURES_DIR / "established_mask.npy")
    emerging_mask = np.load(FEATURES_DIR / "emerging_mask.npy")
    test_mask = np.load(FEATURES_DIR / "test_mask.npy")

    model_types = [
        ("visual", "Visual"),
        ("social_no_prof", "Social (no estimates)"),
        ("social_with_prof", "Social (with estimates)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    for col_idx, (model_suffix, col_title) in enumerate(model_types):
        for row_idx, (market_name, market_mask) in enumerate(
            [("established", established_mask), ("emerging", emerging_mask)]
        ):
            ax = axes[row_idx, col_idx]
            model_id = f"{model_suffix}_{market_name}"
            pred_path = FEATURES_DIR / f"predictions_{model_id}.npy"

            if not pred_path.exists():
                ax.set_title(f"{model_id}\n(not found)")
                continue

            y_pred_all = np.load(pred_path)
            combined_mask = test_mask & market_mask
            y_test = y[combined_mask]
            y_pred_test = y_pred_all[combined_mask]
            r2 = r2_score(y_test, y_pred_test)

            ax.scatter(y_test, y_pred_test, **SCATTER_KWARGS, color="steelblue")
            lims = [1, 7]
            ax.plot(lims, lims, "r--", linewidth=1, alpha=0.7)
            ax.set_xlim(1, 7)
            ax.set_ylim(1, 7)
            ax.set_xlabel("Actual log10(price)")
            ax.set_ylabel("Predicted log10(price)")
            ax.set_title(f"{market_name.capitalize()} - {col_title}\nR² = {r2:.3f}")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "figure_4_market_scatter.png", dpi=200)
    plt.close(fig)
    logger.info("  Saved figure_4_market_scatter.png")


# -----------------------------------------------------------------------
# SHAP plots
# -----------------------------------------------------------------------
def shap_plots() -> None:
    logger.info("Generating SHAP summary plots")

    models_info = [
        ("social_no_prof", "social_no_prof_colnames.npy"),
        ("social_with_prof", "social_with_prof_colnames.npy"),
    ]

    test_mask = np.load(FEATURES_DIR / "test_mask.npy")

    for model_id, colnames_file in tqdm(models_info, desc="SHAP models", leave=False):
        model_path = MODELS_DIR / f"{model_id}.json"
        if not model_path.exists():
            logger.warning("Model %s not found, skipping SHAP", model_path)
            continue

        model = XGBRegressor()
        model.load_model(str(model_path))
        colnames = np.load(FEATURES_DIR / colnames_file, allow_pickle=True)

        X = np.load(FEATURES_DIR / f"{model_id}.npy")
        X_test = X[test_mask]

        # Use a sample for SHAP if test set is large
        max_shap_samples = 2000
        if len(X_test) > max_shap_samples:
            rng = np.random.RandomState(RANDOM_SEED)
            idx = rng.choice(len(X_test), max_shap_samples, replace=False)
            X_shap = X_test[idx]
        else:
            X_shap = X_test

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_shap)

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            shap_values,
            X_shap,
            feature_names=list(colnames),
            show=False,
            max_display=20,
        )
        plt.title(f"SHAP Summary: {model_id}")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"shap_{model_id}.png", dpi=200, bbox_inches="tight")
        plt.close("all")
        logger.info("  Saved shap_%s.png", model_id)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    y, train_mask, test_mask, df = load_common_data()

    steps = [
        ("Figure 1a: UMAP", lambda: figure_1a(df)),
        ("Figure 2: Scatter plots", lambda: figure_2(y, test_mask)),
        ("Figure 3: Feature importance", lambda: figure_3()),
        ("Figure 4: Market scatter", lambda: figure_4(y)),
        ("SHAP summary plots", lambda: shap_plots()),
    ]
    for desc, fn in tqdm(steps, desc="Generating figures"):
        tqdm.write(f"  -> {desc}")
        fn()

    logger.info("All figures generated.")


if __name__ == "__main__":
    main()
