#!/bin/bash
#SBATCH --partition klab-gpu
#SBATCH --gres gpu:H100.10gb
#SBATCH -c 16
#SBATCH --mem 128G
#SBATCH --time 04:00:00
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/multimodal_v4it_%A.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/multimodal_v4it_%A.err

spack load miniconda3
spack load git
eval "$(conda shell.bash hook)"
conda activate miniTHINGS
spack load cuda@11.8.0

cd /share/klab/danthes/rdaubert/GRU

# Multimodal V4+IT concatenation
run_name="rnn_decoding_joint_v4_it_-50-350_loss_at_all"
rnn_config="/share/klab/danthes/rdaubert/GRU/config/rnn_decoder_config_loss_at_last_timestep_false.yaml"

python -u scripts/rnn_decoding_jointV4_IT.py \
    --run-name "$run_name" \
    --decode-time-first=-50 \
    --decode-time-last=350 \
    --avg-time=10 \
    --decode-time-step=10 \
    --rnn-config "$rnn_config" \
    --wandb-name "$run_name"