#!/bin/bash
#SBATCH -p klab-cpu
#SBATCH -c 128
#SBATCH --mem 64G
#SBATCH --time 01:00:00
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/dec_rnn_F_%A.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/dec_rnn_F_%A.err

spack load miniconda3
spack load git
eval "$(conda shell.bash hook)"
conda activate miniTHINGS 

python /share/klab/danthes/rdaubert/GRU/scripts/allMUA_compute_rdm_multi.py
