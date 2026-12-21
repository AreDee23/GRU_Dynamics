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
# CONFIG PER ROI
# ---------------------------------------------------------------
ROI_NAMES=("V1" "V4" "IT")
ROI_INDICES=("1" "2" "3")
MODEL_DIRS=(
  "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_bigT_V1_loss_at_all_T"
  "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_bigT_V4_loss_at_all_T"
  "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_bigT_IT_loss_at_all_T/"
)

i=$SLURM_ARRAY_TASK_ID
roi_name="${ROI_NAMES[$i]}"
model_dir="${MODEL_DIRS[$i]}"

echo "Running confusion matrix computation for ROI=$roi_name"
echo "Model dir: $model_dir"

# RUN — only pass required arguments
python -u /share/klab/danthes/rdaubert/GRU/scripts/Expolartion/compute_confusion_matrices.py \
    --model-dir "$model_dir" \
    --rnn-config /share/klab/danthes/rdaubert/GRU/config/rnn_decoder_config.yaml