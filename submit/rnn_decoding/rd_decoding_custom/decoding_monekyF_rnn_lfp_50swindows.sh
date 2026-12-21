#!/bin/bash
#SBATCH --partition klab-gpu
#SBATCH --gres gpu:H100.10gb
#SBATCH -c 16
#SBATCH --mem 128G
#SBATCH --time 12:00:00  # Increased time significantly to allow for parallel runs
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/dec_rnn_F_%A_%a.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/dec_rnn_F_%A_%a.err

# Define the array size: 8 windows (from the previous script)
# The array index $SLURM_ARRAY_TASK_ID will run from 0 to 7
#SBATCH --array=0-7

spack load miniconda3
spack load git
eval "$(conda shell.bash hook)"
conda activate miniTHINGS
spack load cuda@11.8.0

cd /share/klab/danthes/rdaubert/GRU

monkey="monkeyF"
labels="category"
baseline=0
standardize_data=1
dprime_thresh=1.5
sessions_channel_select="0 1 2 3 4 5"
neural_data="lfp"
session_number="0 1 2 3 4 5"
array_id="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16"
rois="3"
rnn_config="/share/klab/danthes/rdaubert/GRU/config/rnn_decoder_config_loss_at_last_timestep_false.yaml"
decode_time_step=10
avg_input=0
avg_input_n_steps=20
avg_time=10 #bin size

avg_input_args=""
if [ "$avg_input" -eq 1 ]; then
    avg_input_args="--avg-input --avg-input-n-steps $avg_input_n_steps"
fi

# --- Dynamic Window Definition ---
# Defines the time windows to test: (Start End)
TIME_WINDOWS=(
    "-50 0"
    "0 50"
    "50 100"
    "100 150"
    "150 200"
    "200 250"
    "250 300"
    "300 350"
)

# Get the current array task ID (0 through 7)
TASK_ID=$SLURM_ARRAY_TASK_ID

# Parse the corresponding time window based on the array ID
# Note: We use ${TIME_WINDOWS[$TASK_ID]} to get the correct pair
read decode_time_first decode_time_last <<< "${TIME_WINDOWS[$TASK_ID]}"

# Construct a unique run name for this specific time window, incorporating the array ID
run_name="monkeyF_rnn_lfp_${decode_time_first}-${decode_time_last}_loss_at_all_TS_IT"

echo "========================================================="
echo "Starting decoding run for Task ID: $TASK_ID"
echo "Time Window: $decode_time_first to $decode_time_last"
echo "Run Name: $run_name"
echo "========================================================="

# Execute the decoding script with the dynamically updated parameters
python -u /share/klab/danthes/rdaubert/GRU/scripts/allMUA_decoding_rnn_fix.py \
    --standardize-data $standardize_data \
    --baseline $baseline \
    --monkey $monkey \
    --good-channel-threshold $dprime_thresh \
    --labels $labels \
    --session-ids-for-channel-selection $sessions_channel_select \
    --run-name "$run_name" \
    --neural-data $neural_data \
    --array-indices $array_id \
    --session-ids $session_number \
    --rois $rois \
    --rnn-config $rnn_config \
    --decode-time-first $decode_time_first \
    --decode-time-last $decode_time_last \
    --decode-time-step $decode_time_step \
    --wandb-name "$run_name" \
    --avg-time $avg_time \
    $avg_input_args

echo "Task ID $TASK_ID completed."

