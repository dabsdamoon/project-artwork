#!/usr/bin/env bash
# Full pipeline: extract features, prepare, train, classify, generate figures.
#
# Usage:
#   bash run_analysis.sh              # CPU (default)
#   bash run_analysis.sh --device cuda  # GPU
#
# Logs are written to both the terminal and a timestamped log file.

set -euo pipefail

DEVICE="cpu"
if [[ "${1:-}" == "--device" && -n "${2:-}" ]]; then
    DEVICE="$2"
fi

CONDA_ENV="art-auction"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/run_analysis_${TIMESTAMP}.log"

echo "=========================================="
echo "  Artwork Price Prediction Pipeline"
echo "=========================================="
echo "Device:    $DEVICE"
echo "Log file:  $LOG_FILE"
echo "Started:   $(date)"
echo "=========================================="

# Helper: run a step, logging to both terminal and file
run_step() {
    local step_num="$1"
    local description="$2"
    local script="$3"
    shift 3
    local extra_args=("$@")

    echo ""
    echo "=========================================="
    echo "  STEP ${step_num}: ${description}"
    echo "  $(date)"
    echo "=========================================="

    conda run -n "$CONDA_ENV" python "$SCRIPT_DIR/$script" "${extra_args[@]}" 2>&1 | tee -a "$LOG_FILE"
    local exit_code=${PIPESTATUS[0]}

    if [ $exit_code -ne 0 ]; then
        echo "STEP ${step_num} FAILED (exit code $exit_code). See $LOG_FILE"
        exit $exit_code
    fi

    echo "STEP ${step_num} completed at $(date)"
}

# Pipeline
run_step 1 "Extract visual features"  scripts/01_extract_visual_features.py --device "$DEVICE"
run_step 2 "Prepare feature matrices" scripts/02_prepare_features.py
run_step 3 "Train models"             scripts/03_train_models.py
run_step 4 "Classify metadata"        scripts/04_classify_metadata.py
run_step 5 "Generate figures"          scripts/05_generate_figures.py

echo ""
echo "=========================================="
echo "  ALL STEPS COMPLETED SUCCESSFULLY"
echo "  Finished: $(date)"
echo "  Log: $LOG_FILE"
echo "=========================================="
