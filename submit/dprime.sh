#!/bin/bash
#SBATCH -p klab-cpu
#SBATCH -c 32
#SBATCH --mem 200G
#SBATCH --time 01:00:00
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/dprime_%A.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/dprime_F_%A.err

spack load miniconda3
spack load git
eval "$(conda shell.bash hook)"
conda activate miniTHINGS
cd /share/klab/danthes/rdaubert/GRU

export WANDB_API_KEY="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"

python /share/klab/danthes/rdaubert/GRU/scripts/allMUA_dprime_new.py --neural-data mua