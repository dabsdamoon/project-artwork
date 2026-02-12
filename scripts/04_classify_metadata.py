#!/usr/bin/env python3
"""Visual -> metadata classification (Table 2).

Predicts 4 metadata targets from visual features using XGBClassifier and
compares accuracy to a dummy classifier (majority class baseline).

Usage:
    python scripts/04_classify_metadata.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score
from tqdm import tqdm
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.config import (  # noqa: E402
    CASE_ID_COL,
    EDUCATION_COLS,
    ELITE_SCHOOL_COLS,
    FEATURES_DIR,
    GENDER_COLS,
    GENRE_COLS,
    METADATA_CSV,
    METRICS_DIR,
    RANDOM_SEED,
    SPLITS_CSV,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# Classification targets: (name, list of one-hot columns)
CLASSIFICATION_TARGETS: list[tuple[str, list[str]]] = [
    ("gender", GENDER_COLS),
    ("education", EDUCATION_COLS),
    ("elite_school", ELITE_SCHOOL_COLS),
    ("genre", GENRE_COLS),
]


def build_labels(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Convert one-hot columns to integer class labels via argmax."""
    return df[cols].values.argmax(axis=1)


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info("Loading metadata and splits")
    df_meta = pd.read_csv(METADATA_CSV, encoding="latin-1")
    df_splits = pd.read_csv(SPLITS_CSV)
    df = df_meta.merge(df_splits[[CASE_ID_COL, "split"]], on=CASE_ID_COL)

    # Load visual features (full 102-dim PCA)
    X = np.load(FEATURES_DIR / "visual_full_102.npy")
    train_mask = np.load(FEATURES_DIR / "train_mask.npy")
    test_mask = np.load(FEATURES_DIR / "test_mask.npy")

    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]

    results: dict[str, dict[str, float | int | str]] = {}

    for target_name, target_cols in tqdm(CLASSIFICATION_TARGETS, desc="Classification targets"):
        logger.info("--- Classification target: %s ---", target_name)

        # Build labels
        y = build_labels(df, target_cols)
        n_classes = len(target_cols)

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        # Majority class (dummy) baseline
        dummy = DummyClassifier(strategy="most_frequent", random_state=RANDOM_SEED)
        dummy.fit(X_train, y_train)
        dummy_acc = accuracy_score(y_test, dummy.predict(X_test))
        majority_class = target_cols[int(dummy.class_prior_.argmax())]

        # XGBClassifier
        clf = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            random_state=RANDOM_SEED,
            eval_metric="mlogloss",
            verbosity=0,
        )
        clf.fit(X_train, y_train)
        xgb_acc = accuracy_score(y_test, clf.predict(X_test))

        improvement = xgb_acc - dummy_acc

        logger.info(
            "  %s: dummy=%.4f, xgb=%.4f, improvement=%.4f, n_classes=%d, majority=%s",
            target_name,
            dummy_acc,
            xgb_acc,
            improvement,
            n_classes,
            majority_class,
        )

        results[target_name] = {
            "n_classes": n_classes,
            "class_names": target_cols,
            "majority_class": majority_class,
            "dummy_accuracy": round(dummy_acc, 4),
            "xgb_accuracy": round(xgb_acc, 4),
            "improvement": round(improvement, 4),
        }

    # Save results
    out_path = METRICS_DIR / "table2_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved Table 2 results to %s", out_path)

    logger.info("Classification complete.")


if __name__ == "__main__":
    main()
