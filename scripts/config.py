"""Shared configuration for the artwork price prediction pipeline.

Importable module (not a runnable script) containing paths, constants,
column mappings, and hyperparameter grids.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]

METADATA_CSV = REPO_ROOT / "metadata" / "paper_34200_with_images.csv"
SPLITS_CSV = REPO_ROOT / "metadata" / "paper_34200_splits.csv"

# Results directory: set ARTWORK_RESULTS_DIR env var to override the default.
RESULTS_DIR = Path(os.environ.get("ARTWORK_RESULTS_DIR", "/mnt/d/datasets/24746268/results"))
FEATURES_DIR = RESULTS_DIR / "features"
MODELS_DIR = RESULTS_DIR / "models"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
PCA_COMPONENTS_FULL = 100
PCA_COMPONENTS_MARKET = 10

TARGET_COL = "price_usd"
CASE_ID_COL = "case_id"

# ---------------------------------------------------------------------------
# Column mappings — Table 4 social feature matrix construction
# ---------------------------------------------------------------------------

# Artwork attributes (8)
ARTWORK_COLS: list[str] = [
    "height",
    "width",
    "size_inchsqr",
    "Genre___Photography",
    "Genre___Print",
    "Genre___Sculpture",
    "Genre___Painting",
    "Genre___Others",
]

# Artist attributes (~62)
ARTIST_COLS: list[str] = [
    # Demographics
    "age",
    # Gender (3)
    "gender_NA",
    "gender_female",
    "gender_male",
    # Education (4)
    "edu_NA",
    "edu_abroad",
    "edu_both",
    "edu_domestic",
    # Degree (4)
    "degree_NA",
    "grad",
    "no_degree",
    "undergrad",
    # Elite school (3)
    "elite_school",
    "elite_school_NA",
    "non_elite_school",
    # Award (2)
    "elite_award_not_received",
    "elite_award_received",
    # Career indicators
    "ranking",
    "fest_biennal",
    "solo_show",
    "group_show",
    "private_inst",
    "public_inst",
    "matched_genre",
    "matched_country",
    # Price history prev 5 (4)
    "price_usd_prev_5_mean",
    "price_usd_prev_5_median",
    "price_usd_prev_5_max",
    "price_usd_prev_5_min",
    # Price history prev 10 (4)
    "price_usd_prev_10_mean",
    "price_usd_prev_10_median",
    "price_usd_prev_10_max",
    "price_usd_prev_10_min",
    # Size-weighted price history prev 5 (4)
    "price_same_size_prev_5_max",
    "price_same_size_prev_5_mean",
    "price_same_size_prev_5_median",
    "price_same_size_prev_5_min",
    # Size-weighted price history prev 10 (4)
    "price_same_size_prev_10_max",
    "price_same_size_prev_10_mean",
    "price_same_size_prev_10_median",
    "price_same_size_prev_10_min",
    # Living country (21)
    "Living - Argentina",
    "Living - Australia",
    "Living - Austria",
    "Living - Brazil",
    "Living - China",
    "Living - Denmark",
    "Living - Dutch",
    "Living - France",
    "Living - Germany",
    "Living - India",
    "Living - Italia",
    "Living - Japan",
    "Living - Mexico",
    "Living - Norway",
    "Living - Others",
    "Living - South Africa",
    "Living - Sweden",
    "Living - Swiss",
    "Living - Taiwan",
    "Living - UK",
    "Living - USA",
]

# Market attributes (27)
MARKET_COLS: list[str] = [
    # Count/cost aggregates (8)
    "cnt_mean",
    "cnt_max",
    "cnt_median",
    "cnt_min",
    "cot_mean",
    "cot_max",
    "cot_median",
    "cot_min",
    # Tier (4)
    "Tier - 1",
    "Tier - 2",
    "Tier - 3",
    "Tier - 4",
    # Country (10)
    "Country - Austria",
    "Country - China",
    "Country - Dutch",
    "Country - France",
    "Country - Germany",
    "Country - Japan",
    "Country - Others",
    "Country - Swiss",
    "Country - UK",
    "Country - USA",
    # Continent (4)
    "Continent - East Asia",
    "Continent - Europe",
    "Continent - North America",
    "Continent - Others",
    # Year
    "year",
]

# Professional estimates (2)
PROF_ESTIMATE_COLS: list[str] = [
    "estimate_min_usd",
    "estimate_max_usd",
]

# Composite groups
SOCIAL_NO_PROF: list[str] = ARTWORK_COLS + ARTIST_COLS + MARKET_COLS
SOCIAL_WITH_PROF: list[str] = SOCIAL_NO_PROF + PROF_ESTIMATE_COLS

# ---------------------------------------------------------------------------
# Genre columns (for classification targets in Table 2)
# ---------------------------------------------------------------------------
GENRE_COLS: list[str] = [
    "Genre___Photography",
    "Genre___Print",
    "Genre___Sculpture",
    "Genre___Painting",
    "Genre___Others",
]

GENDER_COLS: list[str] = [
    "gender_NA",
    "gender_female",
    "gender_male",
]

EDUCATION_COLS: list[str] = [
    "edu_NA",
    "edu_abroad",
    "edu_both",
    "edu_domestic",
]

ELITE_SCHOOL_COLS: list[str] = [
    "elite_school",
    "elite_school_NA",
    "non_elite_school",
]

# ---------------------------------------------------------------------------
# Hyperparameter grid
# ---------------------------------------------------------------------------
MAX_DEPTHS: list[int] = [3, 4, 5, 6, 7, 8, 10, 12]
LEARNING_RATES: list[float] = [0.01, 0.03, 0.05, 0.1, 0.2, 0.3]
