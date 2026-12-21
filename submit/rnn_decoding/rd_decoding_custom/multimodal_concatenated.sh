#!/bin/bash
#SBATCH --partition klab-gpu
#SBATCH --gres gpu:H100.10gb
#SBATCH -c 16
#SBATCH --mem 128G
#SBATCH --time 02:00:00
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/multimodal_F_%A.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/multimodal_F_%A.err

spack load miniconda3
spack load git
eval "$(conda shell.bash hook)"
conda activate miniTHINGS
spack load cuda@11.8.0

cd /share/klab/danthes/rdaubert/GRU

# ============================================================
# MULTIMODAL LATE FUSION GRU DECODER
# Combines V4 (ROI 2) + IT (ROI 3) neural activity
# ============================================================

monkey="monkeyF"
labels="category"
baseline=0
standardize_data=1
dprime_thresh=1.5
sessions_channel_select="0 1 2 3 4 5"
neural_data="lfp"
session_number="0 1 2 3 4 5"
array_id="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16"
rnn_config="/share/klab/danthes/rdaubert/GRU/config/rnn_decoder_config_loss_at_last_timestep_false.yaml"

# Time window parameters
decode_time_first=50
decode_time_last=350
decode_time_step=10

# GRU-specific parameters
gru_hidden_dim=256
fusion_fc_dim=512
num_cv_splits=5

# Multimodal parameters (V4=2, IT=3)
rois_v4="2"
rois_it="3"
run_name="multimodal_${decode_time_first}-${decode_time_last}_loss_at_all_TS"

# Optional: control for averaging (set avg_input=1 to disable dynamics)
avg_input=0
avg_input_n_steps=20
avg_time=10

avg_input_args=""
if [ "$avg_input" -eq 1 ]; then
    avg_input_args="--avg-input --avg-input-n-steps $avg_input_n_steps"
fi

echo "=========================================="
echo "Multimodal GRU Decoder"
echo "=========================================="
echo "Run name: $run_name"
echo "Decode window: ${decode_time_first}-${decode_time_last}ms (step: ${decode_time_step}ms)"
echo "ROIs: V4=$rois_v4, IT=$rois_it"
echo "GRU hidden dim: $gru_hidden_dim"
echo "CV splits: $num_cv_splits"
echo "Job ID: $SLURM_JOB_ID"
echo "=========================================="
echo ""

python -u /share/klab/danthes/rdaubert/GRU/scripts/allMUA_decoding_rnn_multimodal.py \
    --standardize-data $standardize_data \
    --baseline $baseline \
    --monkey $monkey \
    --good-channel-threshold $dprime_thresh \
    --labels $labels \
    --session-ids-for-channel-selection $sessions_channel_select \
    --run-name $run_name \
    --neural-data $neural_data \
    --array-indices $array_id \
    --session-ids $session_number \
    --rois-v4 $rois_v4 \
    --rois-it $rois_it \
    --rnn-config $rnn_config \
    --decode-time-first $decode_time_first \
    --decode-time-last $decode_time_last \
    --decode-time-step $decode_time_step \
    --gru-hidden-dim $gru_hidden_dim \
    --fusion-fc-dim $fusion_fc_dim \
    --num-cv-splits $num_cv_splits \
    --wandb-name $run_name \
    --wandb-project "miniTHINGS_rnn_decoding" \
    --avg-time $avg_time \
    $avg_input_args

echo ""
echo "=========================================="
echo "Multimodal GRU Decoder Complete!"
echo "=========================================="
echo "Results saved to:"
echo "  results/rnn_decoding/phases/${run_name}/"
echo ""