# Project: Artwork Price Prediction Pipeline

Replication of Lee et al. (2024) "Social signals predict contemporary art prices better than visual features" (s41598-024-60957-z).

## Dataset

- **34,200 artworks** sold at auction up to 2012
- Metadata: `metadata/paper_34200_with_images.csv` (138 columns)
- Train/test splits: `metadata/paper_34200_splits.csv`
- Images indexed via `img_abspath` column; stored on `/mnt/d/datasets/24746268/img_all`

## Target Variable

`log10(price_usd)` — confirmed by Figure 2 axis labels (range 1-7).

## Preprocessor API

```python
from preprocessor import FeatureExtractor, FeatureExtractionResult

extractor = FeatureExtractor(resnet_weights="DEFAULT", device="cuda")
result = extractor.extract_from_path("image.jpg")
# result.gist       -> (960,)
# result.hog        -> (2915,)
# result.color_histogram -> (4096,)
# result.resnet18   -> (1000,)
# result.colorfulness -> (1,)
# result.complexity  -> (1,)
# result.combined   -> (8973,) float32
# result.as_dict()  -> dict of all above + "combined"
```

## Column Groups (see `scripts/config.py`)

- **ARTWORK_COLS** (8): height, width, size_inchsqr + 5 genre dummies
- **ARTIST_COLS** (~62): age, gender, education, degree, elite school, awards, ranking, career indicators, price history (16 cols), living country (21 cols)
- **MARKET_COLS** (27): cnt/cot aggregates (8), tier (4), country (10), continent (4), year
- **PROF_ESTIMATE_COLS** (2): estimate_min_usd, estimate_max_usd

## Pipeline Scripts (run in order)

1. `scripts/01_extract_visual_features.py` — batch image feature extraction
2. `scripts/02_prepare_features.py` — PCA reduction, feature matrix assembly
3. `scripts/03_train_models.py` — XGBoost training, hyperparameter search, evaluation
4. `scripts/04_classify_metadata.py` — visual-to-metadata classification (Table 2)
5. `scripts/05_generate_figures.py` — paper figure replication

## Key Conventions

- All shared paths, column lists, and constants in `scripts/config.py`
- Results written to `results/` (git-ignored)
- PCA fit on training set only; transform all sets
- Missing values left as NaN for XGBoost native handling
- Random seed: 42
- Encoding: `latin-1` for metadata CSV (matches upstream data)
