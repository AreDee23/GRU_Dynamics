#!/bin/bash
#SBATCH --partition klab-gpu
#SBATCH --gres gpu:H100.10gb
#SBATCH -c 16
#SBATCH --mem 128G
#SBATCH --time 01:00:00
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/ffeval_time_resolved_F_%A.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/ffeval_time_resolved_F_%A.err


# -------------------------------
# Environment
# -------------------------------

spack load miniconda3
spack load git

eval "$(conda shell.bash hook)"
conda activate miniTHINGS

spack load cuda@11.8.0


# -------------------------------
# Go to project
# -------------------------------

cd /share/klab/danthes/rdaubert/GRU


# -------------------------------
# Paths
# -------------------------------

model_dir="/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_bigT_IT"

rnn_config="/share/klab/danthes/rdaubert/GRU/config/rnn_decoder_config.yaml"


# -------------------------------
# Run evaluation
# -------------------------------

python -u /share/klab/danthes/rdaubert/GRU/scripts/Expolartion/evaluate_rnn_time_resolved.py \
    --model-dir $model_dir \
    --rnn-config $rnn_config