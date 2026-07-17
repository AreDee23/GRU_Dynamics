#!/bin/bash
#SBATCH --job-name=rdm_computation
#SBATCH --partition=klab-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/scripts/RDMs/logs/%j_rdm.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/scripts/RDMs/logs/%j_rdm.err



spack load miniconda3
spack load git
eval "$(conda shell.bash hook)"
conda activate miniTHINGS
spack load cuda@11.8.0

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start: $(date)"


source ~/.bashrc
conda activate miniTHINGS

cd /share/klab/danthes/rdaubert/GRU/scripts/RDMs

python compute_roi_rdms.py

echo "End: $(date)"

