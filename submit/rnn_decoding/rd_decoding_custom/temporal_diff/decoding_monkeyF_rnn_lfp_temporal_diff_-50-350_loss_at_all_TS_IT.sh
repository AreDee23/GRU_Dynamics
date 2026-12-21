#!/bin/bash
#SBATCH --partition klab-gpu
#SBATCH --gres gpu:H100.10gb
#SBATCH -c 16
#SBATCH --mem 128G
#SBATCH --time 02:00:00
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/dec_rnn_F_%A.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/dec_rnn_F_%A.err

spack load miniconda3
spack load git
eval "$(conda shell.bash hook)"
conda activate miniTHINGS
spack load cuda@11.8.0

cd /share/klab/danthes/rdaubert/GRU



monkey="monkeyF"
labels="category"
baseline=0
standardize_data=0
dprime_thresh=1.5
sessions_channel_select="0 1 2 3 4 5"
run_name="monkeyF_rnn_lfp_temporal_diff_-50-350_loss_at_all_TS_IT"
neural_data="lfp"
session_number="0 1 2 3 4 5"
array_id="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16"
rois="3"
rnn_config="/share/klab/danthes/rdaubert/GRU/config/rnn_decoder_config_loss_at_last_timestep_false.yaml"
decode_time_first=-50
decode_time_last=350
decode_time_step=10
# avg_input: set to 1 to use averaged input control (no dynamics); also set avg_input_n_steps
avg_input=0
avg_input_n_steps=20
avg_time=10 #bin size

avg_input_args=""
if [ "$avg_input" -eq 1 ]; then
    avg_input_args="--avg-input --avg-input-n-steps $avg_input_n_steps"
fi



python -u /share/klab/danthes/rdaubert/GRU/scripts/allMUA_decoding_rnn_fix.py \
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
    --rois $rois \
    --rnn-config $rnn_config \
    --decode-time-first $decode_time_first \
    --decode-time-last $decode_time_last \
    --decode-time-step $decode_time_step \
    --wandb-name $run_name \
    --temporal-diff \
    --avg-time $avg_time \
    $avg_input_args
