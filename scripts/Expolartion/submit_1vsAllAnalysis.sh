#!/bin/bash
#SBATCH --job-name=semantic_analysis
#SBATCH --partition=klab-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/scripts/RDMs/logs/%j_semantic.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/scripts/RDMs/logs/%j_semantic.err

# Load environment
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

cd /share/klab/danthes/rdaubert/GRU

python /share/klab/danthes/rdaubert/GRU/scripts/Expolartion/1vsAllAnalysis.py

echo "End: $(date)"