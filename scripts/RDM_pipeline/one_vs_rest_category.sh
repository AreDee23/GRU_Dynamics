#!/bin/bash
#SBATCH --job-name=ovr_category
#SBATCH --partition=klab-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/scripts/one_vs_rest/logs/%A_%a_cat.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/scripts/one_vs_rest/logs/%A_%a_cat.err
#SBATCH --array=1-3

set -euo pipefail

spack load miniconda3
spack load git
eval "$(conda shell.bash hook)"
conda activate miniTHINGS

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

BASE=/share/klab/danthes/rdaubert/GRU
PROBE=$BASE/scripts/RDM_pipeline/one_vs_rest_category.py

case $SLURM_ARRAY_TASK_ID in
    1) AREA="V1" ;;
    2) AREA="V4" ;;
    3) AREA="IT" ;;
    *) echo "ERROR: Invalid SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"; exit 1 ;;
esac

echo "Job ID: $SLURM_JOB_ID  Area: $AREA  Node: $SLURM_NODELIST"
echo "Start: $(date)"

# The loader uses relative paths (./datasets/..., ./results/...), so run from the base dir
cd "$BASE"

python "$PROBE" \
    --area "$AREA" \
    --decode-time-first=-50 \
    --decode-time-last=350 \
    --decode-time-step=10 \
    --n-perm 200 \
    --out-name "ovr_category_${AREA}"

echo "End: $(date)"