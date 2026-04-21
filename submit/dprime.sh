#!/bin/bash
#SBATCH -p klab-cpu
#SBATCH -c 32
#SBATCH --mem 200G
#SBATCH --time 01:00:00

spack load miniconda3
spack load git
eval "$(conda shell.bash hook)"
conda activate miniTHINGS

python scripts/allMUA_dprime_new.py
