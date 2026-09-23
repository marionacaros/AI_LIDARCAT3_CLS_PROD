#!/bin/bash
# ============================================================================
# Template for LiDAR inference of vehicles.
#
# Fill in the variables below before running this script.
# ============================================================================

set -euo pipefail

#############################################
# CONFIGURATION TO FILL IN
#############################################

# Name of the batch text file to start from.
# Example: blocs_per_inferir_02.txt
# Leave empty to start from the first available batch file.
START_BATCH_FILE=""

# Absolute path to the Python executable that has the project dependencies.
# Example: /your/env/bin/python
PYTHON=""

# Path to the preprocessing script that prepares vehicle point clouds.
PREPROCESS_SCRIPT="src/proc_vehicles.py"

# Path to the inference script that runs the trained vehicle model.
INFERENCE_SCRIPT="src/infer_vehicles_vectorized.py"

# Root directory containing the original LAS/LAZ files to process.
# Example: /your/data/lidar
IN_PATH=""

# Directory with the batch list text files, one file per batch.
LISTS_DIR="doc_txt/llistes_inferencia"

# Directory where preprocessing outputs will be written.
# Example: /your/output/preproc
OUT_PATH=""

# Directory where model predictions will be written.
# Example: /your/output/predictions
PREDICTION_PATH=""

# Directory used to store checkpoint markers and timing logs.
CHECKPOINT_DIR="src/checkpoints_pipeline"

# Dataset identifier expected by the preprocessing and inference scripts.
# Example: LIDARCAT3
DATASET_NAME="LIDARCAT3"

# Number of points sampled per tile.
N_POINTS=4096

# Window size in meters used during preprocessing.
W_SIZE=25

# Sliding-window stride in meters used during preprocessing.
STRIDE=20

# Number of CPU workers used by preprocessing.
CPUS=16

# Maximum number of points allowed per tile before filtering.
MAX_N_PTS=400000

# Path to the trained vehicle model checkpoint.
# Example: /your/project/src/checkpoints/best_vehicles/model.pth
MODEL_CHECKPOINT=""

# Inference device, usually cuda or cpu.
# Example: cuda
DEVICE="cuda"

# Number of worker processes used by inference.
N_WORKERS=8

# Batch size used by the vehicle inference script.
# Example: 16
MODEL_BATCH_SIZE=16

#############################################
# QUICK CHECKLIST
#############################################
# Fill in at least these values before running:
# - PYTHON
# - PREPROCESS_SCRIPT
# - INFERENCE_SCRIPT
# - IN_PATH
# - LISTS_DIR
# - OUT_PATH
# - PREDICTION_PATH
# - CHECKPOINT_DIR
# - MODEL_CHECKPOINT

#############################################
# HELPERS
#############################################

require_value() {
    local name="$1"
    local value="$2"

    if [ -z "${value}" ]; then
        echo "ERROR: ${name} is not set. Please fill it in before running this script."
        exit 1
    fi
}

require_value "PYTHON" "${PYTHON}"
require_value "PREPROCESS_SCRIPT" "${PREPROCESS_SCRIPT}"
require_value "INFERENCE_SCRIPT" "${INFERENCE_SCRIPT}"
require_value "IN_PATH" "${IN_PATH}"
require_value "LISTS_DIR" "${LISTS_DIR}"
require_value "OUT_PATH" "${OUT_PATH}"
require_value "PREDICTION_PATH" "${PREDICTION_PATH}"
require_value "CHECKPOINT_DIR" "${CHECKPOINT_DIR}"
require_value "MODEL_CHECKPOINT" "${MODEL_CHECKPOINT}"

MODEL_NAME="$(basename "${MODEL_CHECKPOINT}" .pth)"

# Optional style settings for terminal output.
NC='\e[0m'
BOLD='\e[1m'
CYAN='\e[36m'
YELLOW='\e[33m'
RED='\e[31m'
GREEN='\e[32m'

TIME_LOG="${CHECKPOINT_DIR}/pipeline_vehicles_times.csv"

if [ ! -f "${TIME_LOG}" ]; then
    echo "batch,preprocess_time_min,inference_time_min,model" > "${TIME_LOG}"
fi

WARNING_SPACE_GB=500
CRITICAL_SPACE_GB=100

check_disk_space() {
    AVAILABLE_GB=$(df -BG "${OUT_PATH}" | awk 'NR==2 {gsub("G","",$4); print $4}')

    if [ "${AVAILABLE_GB}" -lt "${CRITICAL_SPACE_GB}" ]; then
        echo "ERROR: insufficient disk space (${AVAILABLE_GB} GB left)."
        exit 1
    elif [ "${AVAILABLE_GB}" -lt "${WARNING_SPACE_GB}" ]; then
        echo "WARNING: low disk space (${AVAILABLE_GB} GB left)."
    fi
}

mkdir -p "${CHECKPOINT_DIR}" "${OUT_PATH}" "${PREDICTION_PATH}"

mapfile -t BATCH_FILES < <(find "${LISTS_DIR}" -maxdepth 1 -name "*.txt" | sort)
N_BATCHES=${#BATCH_FILES[@]}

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
        echo "ERROR: could not find ${START_BATCH_FILE} in ${LISTS_DIR}."
        exit 1
    fi
fi

for ((i=START_INDEX; i<N_BATCHES; i++)); do
    FILE_LIST="${BATCH_FILES[$i]}"
    BATCH_ID=$((i+1))
    BATCH_OUT_PATH="${OUT_PATH}/batch_${BATCH_ID}"

    PREPROCESS_CHECKPOINT="${CHECKPOINT_DIR}/batch_${BATCH_ID}_vehicles_preprocess.done"
    INFERENCE_CHECKPOINT_1="${CHECKPOINT_DIR}/batch_${BATCH_ID}_vehicles_inference_1.done"

    check_disk_space

    if [ ! -f "${PREPROCESS_CHECKPOINT}" ]; then
        mkdir -p "${BATCH_OUT_PATH}"
        "${PYTHON}" "${PREPROCESS_SCRIPT}" \
            --in_path "${IN_PATH}" \
            --out_path "${BATCH_OUT_PATH}" \
            --dataset_name "${DATASET_NAME}" \
            --w_size "${W_SIZE}" \
            --stride "${STRIDE}" \
            --cpus "${CPUS}" \
            --file_list "${FILE_LIST}" \
            --store_double
        touch "${PREPROCESS_CHECKPOINT}"
    fi

    if [ ! -f "${INFERENCE_CHECKPOINT_1}" ]; then
        "${PYTHON}" "${INFERENCE_SCRIPT}" \
            --in_path "${BATCH_OUT_PATH}" \
            --output_dir "${PREDICTION_PATH}/${MODEL_NAME}/batch_${BATCH_ID}" \
            --model_checkpoint "${MODEL_CHECKPOINT}" \
            --device "${DEVICE}" \
            --n_workers "${N_WORKERS}" \
            --n_sampled_p "${N_POINTS}" \
            --dataset_name "${DATASET_NAME}" \
            --batch_size "${MODEL_BATCH_SIZE}" \
            --start_tile_index 0
        touch "${INFERENCE_CHECKPOINT_1}"
    fi

    echo "${BATCH_ID},0.00,0.00,${MODEL_NAME}" >> "${TIME_LOG}"
done
