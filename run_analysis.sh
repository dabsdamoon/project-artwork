#!/usr/bin/env bash
# Full pipeline: extract features, prepare, train, classify, generate figures.
#
# Usage:
#   bash run_analysis.sh                              # GPU (default for this machine)
#   bash run_analysis.sh --device cpu                 # CPU only
#   bash run_analysis.sh --batch-size 32              # Smaller batches (less VRAM)
#   bash run_analysis.sh --num-workers 3              # Fewer CPU workers
#
# Logs are written to both the terminal and a timestamped log file.

set -euo pipefail

# Defaults tuned for this machine (6 CPUs, RTX 2080 8GB, 16GB RAM)
DEVICE="cuda"
BATCH_SIZE=16
NUM_WORKERS=2

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --device)      DEVICE="$2";      shift 2 ;;
        --batch-size)  BATCH_SIZE="$2";  shift 2 ;;
        --num-workers) NUM_WORKERS="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

CONDA_ENV="art-auction"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/run_analysis_${TIMESTAMP}.log"

echo "=========================================="
echo "  Artwork Price Prediction Pipeline"
echo "=========================================="
echo "Device:      $DEVICE"
echo "Batch size:  $BATCH_SIZE"
echo "CPU workers: $NUM_WORKERS"
echo "Log file:    $LOG_FILE"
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
run_step 1 "Extract visual features"  scripts/01_extract_visual_features.py --device "$DEVICE" --batch-size "$BATCH_SIZE" --num-workers "$NUM_WORKERS"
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
