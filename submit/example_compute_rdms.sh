#!/bin/bash
#SBATCH -p klab-cpu
#SBATCH -c 8
#SBATCH --mem 64G 
#SBATCH --time 01:00:00

spack load miniconda3
spack load git
eval "$(conda shell.bash hook)"
conda activate miniTHINGS 

python scripts/examples/compute_rdms.py
