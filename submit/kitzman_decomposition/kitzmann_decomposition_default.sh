#!/bin/bash
#SBATCH --job-name=kietzmann_decomp
#SBATCH --array=1-3                    # 3 different GRU models
#SBATCH --time=00:30:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/submit/kitzman_decomposition/logs/kitzmann_decomposition_%A.log
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/submit/kitzman_decomposition/logs/kitzmann_decomposition_%A.err

# ============================================================================
# SLURM Configuration for Kietzmann RDM Decomposition
# ============================================================================

# Define different GRU model sets (one per SLURM array task)
declare -A GRU_MODELS

# Task 1: -50-350ms with loss_at_all_T
GRU_MODELS[1]="loss_at_all_TS_-50-350"

# Task 2: -50-350ms with loss_at_last_T
GRU_MODELS[2]="loss_at_last_TS_-50-350"

# Task 3: 50-250ms with loss_at_all_T
GRU_MODELS[3]="loss_at_all_TS_50-250"

# ============================================================================
# Paths2# ============================================================================

REPO_DIR="/share/klab/danthes/rdaubert/GRU"
SCRIPT_DIR="${REPO_DIR}/scripts/RDM_pipeline"
RESULTS_DIR="${REPO_DIR}/results/rdms"
META_CSV="${REPO_DIR}/datasets/stimulus_information.csv"
OUTPUT_BASE_DIR="${REPO_DIR}/results/kietzmann_decomposition"

# ============================================================================
# Select this task's GRU model configuration
# ============================================================================

TASK_ID=${SLURM_ARRAY_TASK_ID}
GRU_CONFIG=${GRU_MODELS[$TASK_ID]}

if [ -z "$GRU_CONFIG" ]; then
    echo "ERROR: No GRU config for task $TASK_ID"
    exit 1
fi

# Parse the config string
IFS='_' read -r LOSS_TYPE WINDOW <<< "$GRU_CONFIG"
RUN_NAME="monkeyF_rnn_lfp_${WINDOW}_${LOSS_TYPE}"

echo "=========================================="
echo "Task $TASK_ID: $RUN_NAME"
echo "=========================================="

# ============================================================================
# Construct GRU RDM filenames
# ============================================================================

GRU_V1="monkeyF_rnn_lfp_${WINDOW}_${LOSS_TYPE}_V1_GRU_averaged_rdms.pkl"
GRU_V4="monkeyF_rnn_lfp_${WINDOW}_${LOSS_TYPE}_V4_GRU_averaged_rdms.pkl"
GRU_IT="monkeyF_rnn_lfp_${WINDOW}_${LOSS_TYPE}_IT_GRU_averaged_rdms.pkl"

# ============================================================================
# Run the decomposition
# ============================================================================

cd "${REPO_DIR}"

python /share/klab/danthes/rdaubert/GRU/scripts/RDM_pipeline/kitzmann_decomposition.py \
    --run-name "${RUN_NAME}" \
    --results-dir "${RESULTS_DIR}" \
    --meta-csv "${META_CSV}" \
    --output-base-dir "${OUTPUT_BASE_DIR}" \
    --gru-rdm-files \
        "V1:${GRU_V1}" \
        "V4:${GRU_V4}" \
        "IT:${GRU_IT}"

echo "Task $TASK_ID completed at $(date)"