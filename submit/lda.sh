#!/bin/bash
#SBATCH --partition klab-gpu
#SBATCH --gres gpu:H100.10gb
#SBATCH -c 8
#SBATCH --mem 128G
#SBATCH --time 06:00:00
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/submit/lda_brain/logs/lda_IT_%A.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/submit/lda_brain/logs/lda_IT_%A.err

spack load miniconda3
spack load git
eval "$(conda shell.bash hook)"
conda activate miniTHINGS
spack load cuda@11.8.0

cd /share/klab/danthes/rdaubert/GRU

ROI=IT
RUN=/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_${ROI}
GRU=/share/klab/danthes/rdaubert/GRU/results/rdms/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_${ROI}_GRU_averaged_rdms.pkl
OUT=/share/klab/danthes/rdaubert/GRU/results/lda_brain_rdm/${ROI}

python -u scripts/RDM_pipeline/lda_brain_rdm.py \
  --run-dir "$RUN" \
  --gru-rdm "$GRU" \
  --output-dir "$OUT" \
  --null \
  --navg 10 \
  --n-samples 200 \
  --seed 42