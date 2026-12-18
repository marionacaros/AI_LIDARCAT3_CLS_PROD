#!/bin/bash
# ============================================================================
# Template for LiDAR inference of vehicles.
#
# Fill in the variables below and run it from anywhere:
#   bash src/templates/run_pipeline_vehicles_inference_template.sh
#
# The script changes to the repository root before running, so relative paths
# below (scripts, lists, checkpoint) are relative to the repository root.
# ============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

#############################################
# CONFIGURATION TO FILL IN
#############################################

# Name of the batch text file to start from.
# Example: blocs_per_inferir_02.txt
# Leave empty to start from the first available batch file.
START_BATCH_FILE=""

# Index of the first tile to infer inside the starting batch (to resume an
# interrupted inference). Only applied to the first batch processed; the
# following batches always start at tile 0.
START_TILE_INDEX=0

# Absolute path to the Python executable that has the project dependencies.
# Example: /your/env/bin/python
PYTHON=""

# Path to the preprocessing script that prepares vehicle point clouds.
PREPROCESS_SCRIPT="src/proc_vehicles.py"

# Path to the inference script that runs the trained vehicle model.
INFERENCE_SCRIPT="src/infer_vehicles_vectorized.py"

# Root directory containing the original LAS/LAZ files to process.
# The batch lists contain file names relative to this directory.
# Example: /your/data/lidar
IN_PATH=""

# Directory with the batch list text files, one file per batch.
# Batches are numbered by their position in the sorted list (first file = 1).
LISTS_DIR="doc_txt/llistes_inferencia"

# Directory where preprocessing outputs will be written.
# Example: /your/output/preproc
OUT_PATH=""

# Directory where model predictions will be written.
# Example: /your/output/predictions
PREDICTION_PATH=""

# Directory used to store checkpoint markers (.done) and timing logs.
# Leave empty to use OUT_PATH/checkpoints_pipeline. Do not share it with
# another run that writes to a different OUT_PATH: completed batches are
# skipped based on these markers.
CHECKPOINT_DIR=""

# Dataset identifier used in the preprocessed file names.
DATASET_NAME="LIDARCAT3"

# Number of points sampled per window in inference.
N_POINTS=4096

# Window size in meters used during preprocessing (integer).
W_SIZE=25

# Sliding-window stride in meters used during preprocessing (integer).
STRIDE=20

# Number of CPU workers used by preprocessing.
CPUS=16

# Keep only windows that overlap the urban mask (true/false).
USE_URBAN_MASK=true

# GeoTIFF urban mask (value 1 = urban). Required if USE_URBAN_MASK=true.
# Example: /your/data/mascara_cobertes_cotxes_buffer30.tif
URBAN_MASK_PATH=""

# Path to the trained vehicle model checkpoint.
# Example: src/checkpoints/best_vehicles/model.pth
MODEL_CHECKPOINT=""

# Inference device, usually cuda or cpu.
DEVICE="cuda"

# Number of worker processes used by inference.
N_WORKERS=8

# Batch size used by the vehicle inference script.
MODEL_BATCH_SIZE=16

# Free space thresholds on OUT_PATH (GB).
WARNING_SPACE_GB=500
CRITICAL_SPACE_GB=100

#############################################
# QUICK CHECKLIST
#############################################
# Fill in at least these values before running:
# - PYTHON
# - IN_PATH
# - OUT_PATH
# - PREDICTION_PATH
# - MODEL_CHECKPOINT
# - URBAN_MASK_PATH (or USE_URBAN_MASK=false)

#############################################
# CHECKS
#############################################

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

require_value() {
    local name="$1"
    local value="$2"

    if [ -z "${value}" ]; then
        fail "${name} is not set. Please fill it in before running this script."
    fi
}

require_value "PYTHON" "${PYTHON}"
require_value "PREPROCESS_SCRIPT" "${PREPROCESS_SCRIPT}"
require_value "INFERENCE_SCRIPT" "${INFERENCE_SCRIPT}"
require_value "IN_PATH" "${IN_PATH}"
require_value "LISTS_DIR" "${LISTS_DIR}"
require_value "OUT_PATH" "${OUT_PATH}"
require_value "PREDICTION_PATH" "${PREDICTION_PATH}"
require_value "MODEL_CHECKPOINT" "${MODEL_CHECKPOINT}"

[ -x "${PYTHON}" ] || fail "PYTHON is not an executable file: ${PYTHON}"
[ -f "${PREPROCESS_SCRIPT}" ] || fail "PREPROCESS_SCRIPT not found: ${PREPROCESS_SCRIPT}"
[ -f "${INFERENCE_SCRIPT}" ] || fail "INFERENCE_SCRIPT not found: ${INFERENCE_SCRIPT}"
[ -d "${IN_PATH}" ] || fail "IN_PATH is not a directory: ${IN_PATH}"
[ -d "${LISTS_DIR}" ] || fail "LISTS_DIR is not a directory: ${LISTS_DIR}"
[ -f "${MODEL_CHECKPOINT}" ] || fail "MODEL_CHECKPOINT not found: ${MODEL_CHECKPOINT}"
case "${USE_URBAN_MASK}" in
    true)
        require_value "URBAN_MASK_PATH" "${URBAN_MASK_PATH}"
        [ -f "${URBAN_MASK_PATH}" ] || fail "URBAN_MASK_PATH not found: ${URBAN_MASK_PATH}"
        URBAN_MASK_ARGS=(--urban_mask_path "${URBAN_MASK_PATH}")
        ;;
    false)
        URBAN_MASK_ARGS=(--no_urban_mask)
        ;;
    *)
        fail "USE_URBAN_MASK must be true or false."
        ;;
esac
[[ "${START_TILE_INDEX}" =~ ^[0-9]+$ ]] || fail "START_TILE_INDEX must be a non-negative integer."

CHECKPOINT_DIR="${CHECKPOINT_DIR:-${OUT_PATH}/checkpoints_pipeline}"
MODEL_NAME="$(basename "${MODEL_CHECKPOINT}" .pth)"

#############################################
# HELPERS
#############################################

check_disk_space() {
    local available_gb
    available_gb=$(df -P -BG "${OUT_PATH}" | awk 'NR==2 {gsub("G","",$4); print $4}')

    if [ "${available_gb}" -lt "${CRITICAL_SPACE_GB}" ]; then
        fail "insufficient disk space on ${OUT_PATH} (${available_gb} GB left)."
    elif [ "${available_gb}" -lt "${WARNING_SPACE_GB}" ]; then
        echo "WARNING: low disk space on ${OUT_PATH} (${available_gb} GB left)."
    fi
}

elapsed_min() {
    awk "BEGIN {printf \"%.2f\", ($(date +%s) - $1) / 60}"
}

#############################################
# MAIN PIPELINE
#############################################

mkdir -p "${CHECKPOINT_DIR}" "${OUT_PATH}" "${PREDICTION_PATH}"

TIME_LOG="${CHECKPOINT_DIR}/pipeline_vehicles_times.csv"
if [ ! -f "${TIME_LOG}" ]; then
    echo "batch,preprocess_time_min,inference_time_min,model" > "${TIME_LOG}"
fi

mapfile -t BATCH_FILES < <(find "${LISTS_DIR}" -maxdepth 1 -name "*.txt" | sort)
N_BATCHES=${#BATCH_FILES[@]}
[ "${N_BATCHES}" -gt 0 ] || fail "no .txt batch lists found in ${LISTS_DIR}."

START_INDEX=0
if [ -n "${START_BATCH_FILE}" ]; then
    FOUND=false
    for i in "${!BATCH_FILES[@]}"; do
        if [ "$(basename "${BATCH_FILES[$i]}")" = "${START_BATCH_FILE}" ]; then
            START_INDEX=$i
            FOUND=true
            break
        fi
    done

    if [ "${FOUND}" = false ]; then
        fail "could not find ${START_BATCH_FILE} in ${LISTS_DIR}."
    fi
fi

echo "Repository root : ${REPO_ROOT}"
echo "Input path      : ${IN_PATH}"
echo "Batches         : ${N_BATCHES} (starting at $((START_INDEX+1)))"
echo "Model           : ${MODEL_NAME}"
echo "Checkpoints     : ${CHECKPOINT_DIR}"

for ((i=START_INDEX; i<N_BATCHES; i++)); do
    FILE_LIST="${BATCH_FILES[$i]}"
    BATCH_ID=$((i+1))
    BATCH_OUT_PATH="${OUT_PATH}/batch_${BATCH_ID}"
    BATCH_PRED_PATH="${PREDICTION_PATH}/${MODEL_NAME}/batch_${BATCH_ID}"

    PREPROCESS_CHECKPOINT="${CHECKPOINT_DIR}/batch_${BATCH_ID}_vehicles_preprocess.done"
    INFERENCE_CHECKPOINT="${CHECKPOINT_DIR}/batch_${BATCH_ID}_vehicles_inference_${MODEL_NAME}.done"

    if [ "${i}" -eq "${START_INDEX}" ]; then
        TILE_INDEX="${START_TILE_INDEX}"
    else
        TILE_INDEX=0
    fi

    PREPROCESS_TIME_MIN="0.00"
    INFERENCE_TIME_MIN="0.00"

    echo ""
    echo "=============================================="
    echo " Batch ${BATCH_ID} / ${N_BATCHES}: $(basename "${FILE_LIST}")"
    echo "=============================================="

    check_disk_space

    if [ -f "${PREPROCESS_CHECKPOINT}" ]; then
        echo "Preprocessing of batch ${BATCH_ID} already done, skipping."
    else
        START_TIME=$(date +%s)
        mkdir -p "${BATCH_OUT_PATH}"
        "${PYTHON}" "${PREPROCESS_SCRIPT}" \
            --in_path "${IN_PATH}" \
            --out_path "${BATCH_OUT_PATH}" \
            --dataset_name "${DATASET_NAME}" \
            --w_size "${W_SIZE}" \
            --stride "${STRIDE}" \
            --cpus "${CPUS}" \
            --file_list "${FILE_LIST}" \
            "${URBAN_MASK_ARGS[@]}" \
            --store_double
        touch "${PREPROCESS_CHECKPOINT}"
        PREPROCESS_TIME_MIN=$(elapsed_min "${START_TIME}")
        echo "Preprocessing of batch ${BATCH_ID} finished in ${PREPROCESS_TIME_MIN} min."
    fi

    if [ -f "${INFERENCE_CHECKPOINT}" ]; then
        echo "Inference of batch ${BATCH_ID} with ${MODEL_NAME} already done, skipping."
    elif ! compgen -G "${BATCH_OUT_PATH}/*.pt" > /dev/null; then
        echo "WARNING: no windows (.pt) in ${BATCH_OUT_PATH}, nothing to infer for batch ${BATCH_ID}."
        touch "${INFERENCE_CHECKPOINT}"
    else
        START_TIME=$(date +%s)
        "${PYTHON}" "${INFERENCE_SCRIPT}" \
            --in_path "${BATCH_OUT_PATH}" \
            --output_dir "${BATCH_PRED_PATH}" \
            --model_checkpoint "${MODEL_CHECKPOINT}" \
            --device "${DEVICE}" \
            --n_workers "${N_WORKERS}" \
            --n_sampled_p "${N_POINTS}" \
            --dataset_name "${DATASET_NAME}" \
            --batch_size "${MODEL_BATCH_SIZE}" \
            --start_tile_index "${TILE_INDEX}"
        touch "${INFERENCE_CHECKPOINT}"
        INFERENCE_TIME_MIN=$(elapsed_min "${START_TIME}")
        echo "Inference of batch ${BATCH_ID} finished in ${INFERENCE_TIME_MIN} min."
    fi

    echo "${BATCH_ID},${PREPROCESS_TIME_MIN},${INFERENCE_TIME_MIN},${MODEL_NAME}" >> "${TIME_LOG}"
done

echo ""
echo "Pipeline finished. Predictions in ${PREDICTION_PATH}/${MODEL_NAME}"
