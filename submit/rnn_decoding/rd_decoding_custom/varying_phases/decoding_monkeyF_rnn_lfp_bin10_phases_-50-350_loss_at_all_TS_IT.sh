#!/bin/bash
#SBATCH --partition klab-gpu
#SBATCH --gres gpu:H100.10gb
#SBATCH -c 16
#SBATCH --mem 128G
#SBATCH --time 02:00:00
#SBATCH --array=1
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/dec_rnn_F_dynsweep_%A_%a.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/dec_rnn_F_dynsweep_%A_%a.err

# ============================================================================
# Dynamics sweep:
# Task 1: Shuffled 40 phases (Temporal control for smoothed input)
# Task 2: Shuffled Full resolution (Temporal control for raw input)
# Task 3: Full resolution + Whole-average (Testing the averaging mechanism)
# ============================================================================

spack load miniconda3
spack load git
eval "$(conda shell.bash hook)"
conda activate miniTHINGS
spack load cuda@11.8.0

cd /share/klab/danthes/rdaubert/GRU

# ---- fixed across all tasks ----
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
decode_time_first=-50
decode_time_last=350
decode_time_step=10
avg_input_n_steps=20
avg_time=1

# ---- per-task logic ----
TASK_ID=${SLURM_ARRAY_TASK_ID}

# Default values
avg_input=0
avg_input_phases=""
shuffle_phase_order=0

case $TASK_ID in
    1) avg_input_phases=1;  shuffle_phase_order=0 ;;
    2) avg_input_phases=2;  shuffle_phase_order=1 ;;
    3) avg_input_phases=8;  shuffle_phase_order=0 ;;
    4) avg_input_phases=16;  shuffle_phase_order=0 ;;
    5) avg_input_phases="";  shuffle_phase_order=0 ;;   # full resolution (original strided path)
    6) avg_input_phases=2;  shuffle_phase_order=1 ;;    # shuffled controls
    7) avg_input_phases=8;  shuffle_phase_order=1 ;;
    8) avg_input_phases=16;  shuffle_phase_order=1 ;;
    9) avg_input_phases="";  shuffle_phase_order=1 ;;
    *)
        echo "ERROR: Invalid SLURM_ARRAY_TASK_ID=$TASK_ID"
        exit 1
        ;;
esac
# Construct label for run_name
if [ -z "$avg_input_phases" ]; then
    phase_label="full"
else
    phase_label="${avg_input_phases}p"
fi

run_name="monkeyF_rnn_lfp_dynsweep_${phase_label}_shuf${shuffle_phase_order}_IT"

echo "=========================================="
echo "Task $TASK_ID"
echo "  avg_input           = $avg_input"
echo "  avg_input_phases    = ${avg_input_phases:-<unset -> full resolution>}"
echo "  shuffle_phase_order = $shuffle_phase_order"
echo "  run_name            = $run_name"
echo "=========================================="

# ---- build optional arg strings ----
avg_input_args=""
if [ "$avg_input" -eq 1 ]; then
    avg_input_args="--avg-input --avg-input-n-steps $avg_input_n_steps"
fi

phases_args=""
if [ -n "$avg_input_phases" ]; then
    phases_args="--avg-input-phases $avg_input_phases"
    if [ "$shuffle_phase_order" -eq 1 ]; then
        phases_args="$phases_args --shuffle-phase-order"
    fi
elif [ "$shuffle_phase_order" -eq 1 ]; then
    # Special case: if phases is empty but we want to shuffle the "full" sequence
    # This assumes your script handles --shuffle-phase-order even when phases is unset
    phases_args="--shuffle-phase-order"
fi

# ============================================================================
# Run
# ============================================================================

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
    --avg-time $avg_time \
    $avg_input_args \
    $phases_args

exit_code=$?
echo "Task $TASK_ID ($run_name) completed with exit code $exit_code at $(date)"
exit $exit_code
