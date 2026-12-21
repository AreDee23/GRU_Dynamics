#!/bin/bash
#SBATCH --job-name=kietzmann_decomp
#SBATCH --array=1-3
#SBATCH --time=00:30:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/submit/kitzman_decomposition/logs/kitzmann_decomposition_%A.log
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/submit/kitzman_decomposition/logs/kitzmann_decomposition_%A.err



spack load miniconda3
spack load git
eval "$(conda shell.bash hook)"
conda activate miniTHINGS

# ============================================================================
# Direct filename specification (no parsing)
# ============================================================================

TASK_ID=${SLURM_ARRAY_TASK_ID}

case $TASK_ID in
    1)
        RUN_NAME="monkeyF_rnn_lfp_bin5_-50-350_loss_at_all_TS_fold0"
        GRU_V1="monkeyF_rnn_lfp_bin5_-50-350_loss_at_all_TS_V1_GRU_hidden_fold0_rdms.pkl"
        GRU_V4="monkeyF_rnn_lfp_bin5_-50-350_loss_at_all_TS_V4_GRU_hidden_fold0_rdms.pkl"
        GRU_IT="monkeyF_rnn_lfp_bin5_-50-350_loss_at_all_TS_IT_GRU_hidden_fold0_rdms.pkl"
        ;;

    2)
        RUN_NAME="monkeyF_rnn_lfp_bin5_z-50-350_loss_at_last_TS_fold01"
        GRU_V1="monkeyF_rnn_lfp_bin5_-50-350_loss_at_all_TS_V1_GRU_hidden_fold1_rdms.pkl"
        GRU_V4="monkeyF_rnn_lfp_bin5_-50-350_loss_at_all_TS_V4_GRU_hidden_fold1_rdms.pkl"
        GRU_IT="monkeyF_rnn_lfp_bin5_-50-350_loss_at_all_TS_IT_GRU_hidden_fold1_rdms.pkl"
         ;;
    3)
        RUN_NAME="monkeyF_rnn_lfp_bin5_50-250_loss_at_all_TS_fold2"
        GRU_V1="monkeyF_rnn_lfp_bin5_-50-350_loss_at_all_TS_V1_GRU_hidden_fold2_rdms.pkl"
        GRU_V4="monkeyF_rnn_lfp_bin5_-50-350_loss_at_all_TS_V4_GRU_hidden_fold2_rdms.pkl"
        GRU_IT="monkeyF_rnn_lfp_bin5_-50-350_loss_at_all_TS_IT_GRU_hidden_fold2_rdms.pkl"
         ;;
    *)
        echo "ERROR: Invalid SLURM_ARRAY_TASK_ID=$TASK_ID"
        exit 1
        ;;
esac

echo "=========================================="
echo "Task $TASK_ID: $RUN_NAME"
echo "GRU files:"
echo "  V1: $GRU_V1"
echo "  V4: $GRU_V4"
echo "  IT: $GRU_IT"
echo "=========================================="

# ============================================================================
# Paths
# ============================================================================

REPO_DIR="/share/klab/danthes/rdaubert/GRU"
SCRIPT_DIR="${REPO_DIR}/scripts/RDM_pipeline"
RESULTS_DIR="${REPO_DIR}/results/rdms"
META_CSV="${REPO_DIR}/datasets/stimulus_information.csv"
OUTPUT_BASE_DIR="${REPO_DIR}/results/kietzmann_decomposition"

# ============================================================================
# Verify files exist before running
# ============================================================================

for FILE in "$GRU_V1" "$GRU_V4" "$GRU_IT"; do
    if [ ! -f "${RESULTS_DIR}/${FILE}" ]; then
        echo "ERROR: File not found: ${RESULTS_DIR}/${FILE}"
        exit 1
    fi
done
echo "✓ All GRU RDM files found"

# ============================================================================
# Run the decomposition
# ============================================================================

cd "${REPO_DIR}"

python "${SCRIPT_DIR}/kitzmann_decomposition.py" \
    --run-name "${RUN_NAME}" \
    --results-dir "${RESULTS_DIR}" \
    --meta-csv "${META_CSV}" \
    --output-base-dir "${OUTPUT_BASE_DIR}" \
    --gru-rdm-files \
        "V1:${GRU_V1}" \
        "V4:${GRU_V4}" \
        "IT:${GRU_IT}"

exit_code=$?
echo "Task $TASK_ID completed with exit code $exit_code at $(date)"
exit $exit_code