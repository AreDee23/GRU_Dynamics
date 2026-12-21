#!/bin/bash
#SBATCH --job-name=preonset_diag
#SBATCH --output=/share/klab/danthes/rdaubert/GRU/scripts/RDM_pipeline/logs_tr/logs_trmake_trials_npz_%j.out
#SBATCH --error=/share/klab/danthes/rdaubert/GRU/scripts/RDM_pipeline/logs_tr/logs_trmake_trials_npz_%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=128G

cd /share/klab/danthes/rdaubert/GRU
/home/student/r/rdaubert/.conda/envs/miniTHINGS/bin/python scripts/RDM_pipeline/diagnostics.py