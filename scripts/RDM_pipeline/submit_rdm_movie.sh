#!/bin/bash
#SBATCH --job-name=rdm_movie
#SBATCH --partition=klab-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/scripts/RDMs/logs/%A_%a_rdm.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/scripts/RDMs/logs/%A_%a_rdm.err
#SBATCH --array=1-2

set -euo pipefail

spack load miniconda3
eval "$(conda shell.bash hook)"
conda activate miniTHINGS

echo "Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Node:   $SLURM_NODELIST"
echo "Start:  $(date)"

RDM_DIR="/share/klab/danthes/rdaubert/GRU/results/rdms"
declare -A SOURCES

case $SLURM_ARRAY_TASK_ID in
    1)
        RUN_ID="brain_00"
        SOURCES[V1_restandardized]="$RDM_DIR/V1_rdms_restandardized.pkl"
        SOURCES[V4_restandardized]="$RDM_DIR/V4_rdms_restandardized.pkl"
        SOURCES[IT_restandardized]="$RDM_DIR/IT_rdms_restandardized.pkl"
        ;;
    2)
        RUN_ID="GRU_-50-350_loss_at_all_00"
        PREFIX="$RDM_DIR/monkeyF_rnn_lfp_-50-350_loss_at_all_TS"
        SOURCES[V1]="${PREFIX}_V1_GRU_averaged_rdms.pkl"
        SOURCES[V4]="${PREFIX}_V4_GRU_averaged_rdms.pkl"
        SOURCES[IT]="${PREFIX}_IT_GRU_averaged_rdms.pkl"
        ;;
    *)
        echo "ERROR: Invalid SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"
        exit 1
        ;;
esac

# Check that the input files exist before starting
for name in "${!SOURCES[@]}"; do
    [ -f "${SOURCES[$name]}" ] || echo "WARNING: missing $name -> ${SOURCES[$name]}"
done

# Build the JSON string
SOURCES_JSON="{"
first=true
for name in "${!SOURCES[@]}"; do
    $first || SOURCES_JSON+=","
    first=false
    SOURCES_JSON+="\"${name}\":\"${SOURCES[$name]}\""
done
SOURCES_JSON+="}"

echo "Run ID:  $RUN_ID"
echo "Sources: $SOURCES_JSON"

python /share/klab/danthes/rdaubert/GRU/scripts/RDM_pipeline/rdm_movie_copy.py \
    --run-id "$RUN_ID" \
    --sources "$SOURCES_JSON"

echo "End: $(date)"