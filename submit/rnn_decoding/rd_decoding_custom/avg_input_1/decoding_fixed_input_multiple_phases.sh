#!/bin/bash
#SBATCH --partition klab-gpu
#SBATCH --gres gpu:H100.10gb
#SBATCH -c 16
#SBATCH --mem 128G
#SBATCH --time 02:00:00
#SBATCH --array=1-5
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/dec_rnn_F_dynsweep_%A_%a.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/dec_rnn_F_dynsweep_%A_%a.err

# ============================================================================
# Dynamics sweep: does the GRU's advantage come from tracking a sequence of
# distinct moments, or just from having more recurrent steps to compute with?
#
# Tasks 1-5: real temporal order, phase count = 1, 2, 4, 8, full-resolution
# Tasks 6-8: shuffled temporal order (control), phase count = 2, 4, 8
#   (phases=1 has no shuffled variant -- shuffling a length-1 sequence is a no-op)
#
# avg_time is pinned to 1 (finest resolution) across ALL tasks, so the only
# thing that varies between tasks is sequence length / temporal order --
# not smoothing. See conversation history for why this matters.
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
decode_time_step=10     # only used by the full-resolution (unset-phases) task
avg_input=1
avg_time=10               # pinned to finest resolution for the whole sweep

# ---- per-task: phase count + shuffle flag ----
TASK_ID=${SLURM_ARRAY_TASK_ID}

case $TASK_ID in
    1) avg_input_phases=1;  avg_input_n_steps=1 ;;
    2) avg_input_phases=2;  avg_input_n_steps=2 ;;
    3) avg_input_phases=8;  avg_input_n_steps=8 ;;
    4) avg_input_phases=16; avg_input_n_steps=16 ;;
    5) avg_input_phases=""; avg_input_n_steps=40 ;;   # full resolution (original strided path)

    *)
        echo "ERROR: Invalid SLURM_ARRAY_TASK_ID=$TASK_ID"
        exit 1
        ;#!/bin/bash
#SBATCH --partition klab-gpu
#SBATCH --gres gpu:H100.10gb
#SBATCH -c 16
#SBATCH --mem 128G
#SBATCH --time 02:00:00
#SBATCH --array=1-5
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/dec_rnn_F_avginput_%A_%a.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/dec_rnn_F_avginput_%A_%a.err

# ============================================================================
# avg_input control sweep: repeated static vector (whole-window average),
# matched in iteration count to the phases/full-resolution ladder (1,2,8,16,40).
# Isolates "does iteration count alone help" from "does content/order matter" --
# no per-timestep content variation, no order, only sequence length varies.
#
# avg_time pinned to 10 (matches original paper's preprocessing).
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
rois="1"
rnn_config="/share/klab/danthes/rdaubert/GRU/config/rnn_decoder_config_loss_at_last_timestep_false.yaml"
decode_time_first=-50
decode_time_last=350
decode_time_step=10
avg_time=10               # matches original paper's bin size

# ---- per-task: iteration count only (this script is avg_input-only, no phases) ----
TASK_ID=${SLURM_ARRAY_TASK_ID}

case $TASK_ID in
    1) avg_input_n_steps=1 ;;
    2) avg_input_n_steps=2 ;;
    3) avg_input_n_steps=8 ;;
    4) avg_input_n_steps=16 ;;
    5) avg_input_n_steps=40 ;;   # matches full-resolution's 40-timestep sequence length
    *)
        echo "ERROR: Invalid SLURM_ARRAY_TASK_ID=$TASK_ID"
        exit 1
        ;;
esac

run_name="monkeyF_rnn_lfp_dynsweep_avginput_nsteps${avg_input_n_steps}_IT"

echo "=========================================="
echo "Task $TASK_ID"
echo "  avg_input_n_steps = $avg_input_n_steps"
echo "  avg_time          = $avg_time"
echo "  run_name          = $run_name"
echo "=========================================="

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
    --avg-input \
    --avg-input-n-steps $avg_input_n_steps

exit_code=$?
echo "Task $TASK_ID ($run_name) completed with exit code $exit_code at $(date)"
exit $exit_code
esac

phase_label="${avg_input_phases:-full}"
run_name="monkeyF_rnn_lfp_dynsweep_phases${phase_label}_fixed_input(whole_average)_V4"

echo "=========================================="
echo "Task $TASK_ID"
echo "  avg_input_phases   = ${avg_input_phases:-<unset -> full resolution>}"
echo "  shuffle_phase_order = $shuffle_phase_order"
echo "  avg_time           = $avg_time"
echo "  run_name           = $run_name"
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