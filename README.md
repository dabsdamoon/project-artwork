# Artwork Price Prediction Pipeline

Replication of Lee et al. (2024) ["Social signals predict contemporary art prices better than visual features"](https://doi.org/10.1038/s41598-024-60957-z) (*Scientific Reports*).

The study analyzes 34,200 artworks sold at auction (up to 2012) and demonstrates that social/market metadata (artist reputation, auction house tier, professional estimates) outperforms visual image features (CNN, GIST, HOG, color histograms) in predicting artwork sale prices.

## Repository Structure

```
project-artwork/
├── preprocessor/               # Image feature extraction package
│   ├── __init__.py             #   exports FeatureExtractor, FeatureExtractionResult
│   ├── feature_extractor.py    #   orchestrator for all 6 extractors
│   ├── resnet18_extractor.py   #   ResNet18 ImageNet logits (1000-dim)
│   ├── gist_extractor.py       #   GIST spatial envelope (960-dim)
│   ├── hog_extractor.py        #   Histogram of Oriented Gradients (2915-dim)
│   ├── color_histogram_extractor.py  # 3D color histogram (4096-dim)
│   ├── colorfulness_extractor.py     # Lab-space colorfulness metric (1-dim)
│   ├── complexity_extractor.py       # Canny edge density (1-dim)
│   └── image_utils.py          #   load_rgb_image, to_float01
│
├── scripts/                    # Pipeline scripts (run in order)
│   ├── config.py               #   shared paths, column lists, constants
│   ├── 01_extract_visual_features.py  # Step 1: batch image feature extraction
│   ├── 02_prepare_features.py         # Step 2: PCA reduction + matrix assembly
│   ├── 03_train_models.py             # Step 3: XGBoost training (17 models)
│   ├── 04_classify_metadata.py        # Step 4: visual -> metadata classification
│   ├── 05_generate_figures.py         # Step 5: paper figures + SHAP plots
│   ├── build_paper_metadata.py        # (one-time) build canonical metadata CSV
│   └── build_paper_splits.py          # (one-time) build train/test splits CSV
│
├── tests/
│   └── smoke_test.py           # End-to-end smoke test on 500-row sample
│
├── metadata/                   # (git-ignored) CSV data files
│   ├── paper_34200_with_images.csv   # 138-column metadata (latin-1 encoded)
│   └── paper_34200_splits.csv        # train/test split + market group labels
│
├── results/                    # (git-ignored) all pipeline outputs
│   ├── features/               #   .npy arrays from steps 1-2
│   ├── models/                 #   XGBoost model JSONs from step 3
│   ├── metrics/                #   result JSONs (tables 1-3, figure 2)
│   └── figures/                #   PNG figures + SHAP plots from step 5
│
├── reference/
│   └── s41598-024-60957-z.pdf  # Original paper
│
├── run_analysis.sh             # One-command full pipeline runner
├── requirements.txt            # Python dependencies
├── CLAUDE.md                   # AI assistant project context
└── .gitignore
```

## Setup

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (optional but recommended; RTX 2080 or better)
- ~2 GB RAM + ~100 MB VRAM during feature extraction

### Environment

```bash
conda create -n art-auction python=3.10
conda activate art-auction
pip install -r requirements.txt
```

### Data

The pipeline expects:

| File | Description |
|------|-------------|
| `metadata/paper_34200_with_images.csv` | 34,200-row metadata (138 columns, latin-1 encoded) |
| `metadata/paper_34200_splits.csv` | Train/test split assignments |
| Images at paths in `img_abspath` column | Default: `/mnt/d/datasets/24746268/img_all` |

Override the results directory by setting `ARTWORK_RESULTS_DIR`:

```bash
export ARTWORK_RESULTS_DIR=/path/to/results
```

## Running the Pipeline

### Full pipeline (recommended)

```bash
bash run_analysis.sh                     # GPU (default)
bash run_analysis.sh --device cpu        # CPU only
bash run_analysis.sh --batch-size 32     # smaller GPU batches
bash run_analysis.sh --num-workers 3     # fewer CPU workers
```

### Individual steps

```bash
conda activate art-auction

# Step 1: Extract visual features (~20-30 min GPU, ~3-5 hrs CPU)
python scripts/01_extract_visual_features.py --device cuda --batch-size 64 --num-workers 5

# Step 2: PCA reduction + feature matrix assembly
python scripts/02_prepare_features.py

# Step 3: Train 17 XGBoost models (Tables 1, 3 + Figure 2)
python scripts/03_train_models.py

# Step 4: Visual -> metadata classification (Table 2)
python scripts/04_classify_metadata.py

# Step 5: Generate all paper figures + SHAP plots
python scripts/05_generate_figures.py
```

Use `--resume` on step 1 to skip extraction if output files already exist.

### Smoke test

Runs the full pipeline on a 500-row stratified sample for validation:

```bash
python tests/smoke_test.py --device cuda
python tests/smoke_test.py --device cuda --batch-size 32 --num-workers 4
python tests/smoke_test.py --n-samples 200     # faster
python tests/smoke_test.py --output-dir results/smoke_test_custom
```

## Pipeline Details

### Step 1: Visual Feature Extraction

Extracts 6 feature types (8,973 dimensions total) from each artwork image using a two-phase parallel approach:

| Feature | Dims | Method |
|---------|------|--------|
| ResNet18 | 1000 | ImageNet logits (pretrained) |
| GIST | 960 | Gabor filter spatial envelope |
| HOG | 2915 | Histogram of oriented gradients |
| Color histogram | 4096 | 16-bin 3D RGB histogram |
| Colorfulness | 1 | Lab chromaticity distance |
| Complexity | 1 | Canny edge density |

**Phase 1** batches images through ResNet18 on GPU via `DataLoader` (batch size 64, 4 prefetch workers).
**Phase 2** distributes the 5 CPU extractors across a `multiprocessing.Pool` (default: `cpu_count - 1` workers).

### Step 2: Feature Preparation

- PCA reduction of high-dimensional features (fit on training set only)
- Full visual feature matrix: 100 PCA components + 2 low-dim = 102 features
- Per-market PCA: 10 components for established/emerging sub-models
- Social feature matrices: 97 columns (no estimates) / 99 columns (with estimates)
- Professional estimate baseline: log10(mean(estimate_min, estimate_max))

### Step 3: Model Training

Trains 17 XGBoost regression models with grid search over max depth and learning rate:

- **Table 1**: 6 visual models (all, color, CNN, HOG, GIST, colorfulness+complexity) + baseline
- **Figure 2**: 2 social models (with/without professional estimates) + estimate baseline
- **Table 3**: 6 per-market models (visual, social, social+estimates) x (established, emerging) + baselines

Target: `log10(price_usd)`. Metrics: R-squared and RMSE.

### Step 4: Classification (Table 2)

Trains XGBClassifier to predict metadata categories (genre, gender, education, elite school) from visual features, compared against majority-class baselines.

### Step 5: Figure Generation

Produces all paper figures:

- **Figure 1a**: UMAP embedding of visual features colored by genre
- **Figure 2**: Predicted vs actual scatter plots for social models
- **Figure 3**: Top-20 feature importance (gain) bar charts
- **Figure 4**: Per-market scatter grid (established/emerging x visual/social/social+estimates)
- **SHAP**: Beeswarm summary plots for social models

## Outputs

All outputs are written to `results/` (configurable via `ARTWORK_RESULTS_DIR`):

```
results/
├── features/
│   ├── {gist,hog,color_histogram,resnet18,colorfulness,complexity}_features.npy
│   ├── case_id_order.npy
│   ├── visual_full_102.npy           # PCA-reduced visual features
│   ├── social_no_prof.npy            # 97-col social matrix
│   ├── social_with_prof.npy          # 99-col social matrix
│   ├── y_log10_price.npy             # target variable
│   ├── {train,test,established,emerging}_mask.npy
│   └── predictions_*.npy             # per-model predictions
├── models/
│   └── *.json                        # XGBoost model files
├── metrics/
│   ├── table1_results.json           # Visual model R2/RMSE
│   ├── table2_results.json           # Classification accuracy
│   ├── table3_results.json           # Per-market R2/RMSE
│   └── figure2_results.json          # Social model R2/RMSE
└── figures/
    ├── figure_1a_umap.png
    ├── figure_2_social_scatter.png
    ├── figure_3_feature_importance.png
    ├── figure_4_market_scatter.png
    └── shap_*.png
```

## Key Conventions

- **Target**: `log10(price_usd)`, not price-per-square-inch
- **PCA**: fit on training set only, transform applied to all sets
- **Missing values**: left as NaN for XGBoost native handling
- **Random seed**: 42
- **CSV encoding**: latin-1 (matches upstream data)

## Reference

Lee, S., Lee, S., & Kim, J. (2024). Social signals predict contemporary art prices better than visual features. *Scientific Reports*, 14, 13519. https://doi.org/10.1038/s41598-024-60957-z
