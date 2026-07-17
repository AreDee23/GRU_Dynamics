#!/bin/bash
#SBATCH --partition klab-gpu
#SBATCH --gres gpu:H100.10gb
#SBATCH -c 16
#SBATCH --mem 128G
#SBATCH --time 01:00:00
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/confmat_%A_%a.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/submit/rnn_decoding/logs/confmat_%A_%a.err
#SBATCH --array=0-2

spack load miniconda3
spack load git
eval "$(conda shell.bash hook)"
conda activate miniTHINGS
spack load cuda@11.8.0

cd /share/klab/danthes/rdaubert/GRU

# ---------------------------------------------------------------
# EDIT THESE to match exactly what each ROI model was trained with.
# Pull the real values from the original per-ROI training submission
# scripts / logs — do NOT guess. rois below are placeholders.
# ---------------------------------------------------------------
ROI_NAMES=("V1" "V4" "IT")
ROI_INDICES=("1" "2" "3")           # <-- CONFIRM these against training runs
MODEL_DIRS=(
  "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_bigT_V1"
  "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_bigT_V4"
  "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_bigT_IT"
)

i=$SLURM_ARRAY_TASK_ID
roi_name="${ROI_NAMES[$i]}"
roi_index="${ROI_INDICES[$i]}"
model_dir="${MODEL_DIRS[$i]}"

echo "Running confusion matrix computation for ROI=$roi_name (index=$roi_index)"
echo "Model dir: $model_dir"

monkey="monkeyF"
labels="category"
baseline=0
standardize_data=1
dprime_thresh=1.5
sessions_channel_select="0 1 2 3 4 5"
neural_data="lfp"
session_number="0 1 2 3 4 5"
array_id="1"
rnn_config="/share/klab/danthes/rdaubert/GRU/config/rnn_decoder_config.yaml"

python -u /share/klab/danthes/rdaubert/GRU/scripts/Expolartion/compute_confusion_matrices.py \
    --standardize-data $standardize_data \
    --baseline $baseline \
    --monkey $monkey \
    --good-channel-threshold $dprime_thresh \
    --labels $labels \
    --session-ids-for-channel-selection $sessions_channel_select \
    --neural-data $neural_data \
    --array-indices $array_id \
    --session-ids $session_number \
    --rois "$roi_index" \
    --rnn-config "$rnn_config" \
    --model-dir "$model_dir"