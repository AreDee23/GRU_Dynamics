#!/bin/bash
#SBATCH --job-name=rdm_movie
#SBATCH --partition=klab-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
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

cd /share/klab/danthes/rdaubert/GRU

python /share/klab/danthes/rdaubert/GRU/scripts/RDM_pipeline/rdm_movie.py

echo "End: $(date)"

