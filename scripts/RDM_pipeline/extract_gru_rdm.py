"""
extract_gru_rdms.py
-------------------
Reusable pipeline: given any trained GRU model (.pt) + its results (.pkl),
extracts hidden states at each decoding timestep and computes time-resolved
category-level RDMs in the standard format used by rdm_movie.py.

Usage — change RUN_DIR and FOLD at the top, everything else is automatic:

    python extract_gru_rdms.py

Supports any run from results/rnn_decoding/<run_name>/ as long as it has
a .pkl and matching fold .pt files.

Output:
    results/rdms/<run_name>_GRU_hidden_fold<N>_rdms.pkl
"""

import os
import sys
import glob
import pickle as pkl
import numpy as np
import torch
import pandas as pd
from scipy.spatial.distance import pdist, squareform

import os
GRU_ROOT = "/share/klab/danthes/rdaubert/GRU"


sys.path.insert(0, "/share/klab/danthes/rdaubert/GRU/scripts")

from macaquethings.data_util.load_data import load_data
from macaquethings.data_util.process_data import process_data

# ================================================================== SETTINGS
# ---- change these to run on a different model ----
#RUN_DIR   = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/default"
#FOLD      = 0

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--fold", type=int, default=0, help="which fold to extract")
parser.add_argument("--run-dir", type=str,
                    default="/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_bigT_IT",
                    help="path to rnn_decoding run directory")
args = parser.parse_args()


RUN_DIR = args.run_dir
FOLD    = args.fold

# --------------------------------------------------

SAVEDIR   = "/share/klab/danthes/rdaubert/GRU/results/rdms"
META_CSV  = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"
N_SAMPLES = 1000
NAVG      = 10

os.makedirs(SAVEDIR, exist_ok=True)
np.random.seed(42)

run_name = os.path.basename(RUN_DIR.rstrip("/"))

# ================================================================== find files
pkl_files = glob.glob(f"{RUN_DIR}/*.pkl")
assert len(pkl_files) == 1, f"Expected 1 .pkl in {RUN_DIR}, found: {pkl_files}"
pkl_path   = pkl_files[0]
pt_path    = pkl_path.replace(".pkl", f"-fold_{FOLD}.pt")
assert os.path.exists(pt_path), f"Model file not found: {pt_path}"

print(f"Run         : {run_name}")
print(f"Results pkl : {pkl_path}")
print(f"Model file  : {pt_path}")

# ================================================================== load results
with open(pkl_path, "rb") as f:
    res = pkl.load(f)

data_cfg       = res["data_cfg"]
decode_cfg     = res["decode_cfg"]
fold_splits    = res["fold_splits"]
decoding_times = decode_cfg["decoding_times"]   # [20] ms

train_idx, test_idx = fold_splits[FOLD]
print(f"\nFold {FOLD}: {len(train_idx)} train, {len(test_idx)} test trials")
print(f"Decoding times: {decoding_times[0]:.0f} to {decoding_times[-1]:.0f} ms "
      f"({len(decoding_times)} steps)")
print(f"Signal: {data_cfg['neural_data']}")

# ================================================================== load model
model = torch.load(pt_path, map_location="cpu", weights_only=False)
model.eval()
n_input_channels = model.input_proj[0].in_features
print(f"\nModel loaded: {type(model).__name__}  "
      f"(input={n_input_channels} channels, hidden=64)")

# ================================================================== load data
# use load_data + process_data from macaquethings — EXACTLY as the training
# script did, so channel selection, z-scoring and all preprocessing match
print(f"\nLoading data via macaquethings load_data()...")
print(f"  (replicates training preprocessing exactly, "
      f"including d-prime channel selection)")

time, X, y, groups, im_number, sess_idx, info, data_strs, h5_handle = load_data(
    data_cfg,
    root=GRU_ROOT)

X, groups = process_data(X, sess_idx, im_number, groups, data_cfg)

# X shape after load_data: [trials, channels, time]
print(f"X shape: {X.shape}  [trials, channels, time]")
print(f"n channels used by model: {n_input_channels}")
assert X.shape[1] == n_input_channels, (
    f"Channel mismatch: data has {X.shape[1]} channels "
    f"but model expects {n_input_channels}. "
    
    f"Make sure RUN_DIR points to the right model."
)

# ================================================================== SELECT DECODING TIMESTEPS (FIX APPLIED HERE)
# select the decoding timesteps, filtering to only those that exist in data
time_mask = np.isin(time, decoding_times)
n_found   = time_mask.sum()

if n_found < len(decoding_times):
    print(f"\nWARNING: Only {n_found} of {len(decoding_times)} decoding times found in data.")
    print(f"         Filtering decoding_times to match actual data timesteps.")
    # Keep only the timesteps that were actually found
    decoding_times = time[time_mask]
else:
    print(f"\nOK: All {len(decoding_times)} decoding times found in data.")

X_seq  = X[:, :, time_mask]              # [trials, channels, n_found]
X_seq  = np.transpose(X_seq, (0, 2, 1)) # [trials, n_found, channels]
X_test = X_seq[test_idx]                # [n_test, n_found, channels]
im_test = im_number[test_idx]

print(f"X_test: {X_test.shape}  [test_trials, timesteps, channels]")

# ================================================================== metadata
meta       = pd.read_csv(META_CSV)
id_to_cat  = meta.set_index("im_id")["category"]
categories = np.sort(meta["category"].unique())
n_cats     = len(categories)
trial_cats = id_to_cat.loc[im_test].values
print(f"Test trials: {len(X_test)}, unique categories: {len(np.unique(trial_cats))}")

# ================================================================== extract hidden states
# forward hook on model.gru captures output[0] = [batch, seq_len, 64]
# hidden state at EVERY timestep, not just the final one
hidden_states_list = []

def gru_hook(module, input, output):
    hidden_states_list.append(output[0].detach().cpu().numpy())

hook       = model.gru.register_forward_hook(gru_hook)
BATCH_SIZE = 256
n_test     = len(X_test)
n_batches  = int(np.ceil(n_test / BATCH_SIZE))

print(f"\nExtracting hidden states: {n_test} trials, {n_batches} batches...")
with torch.no_grad():
    for b in range(n_batches):
        start   = b * BATCH_SIZE
        end     = min((b + 1) * BATCH_SIZE, n_test)
        X_batch = torch.tensor(X_test[start:end], dtype=torch.float32)
        _       = model(X_batch)
        if b % 5 == 0:
            print(f"  batch {b+1}/{n_batches}")

hook.remove()
hidden_states = np.concatenate(hidden_states_list, axis=0)  # [n_test, n_found, 64]
print(f"Hidden states: {hidden_states.shape}  [trials, timesteps, hidden_dim]")

# ================================================================== compute RDMs
n_times = len(decoding_times)
n_pairs = n_cats * (n_cats - 1) // 2

cat_trial_indices = {cat: np.where(trial_cats == cat)[0] for cat in categories}
min_trials  = min(len(v) for v in cat_trial_indices.values())
actual_navg = min(NAVG, min_trials)
if actual_navg < NAVG:
    print(f"WARNING: min trials per cat={min_trials}, using navg={actual_navg}")

rdm_samples = np.zeros((n_times, N_SAMPLES, n_pairs), dtype=np.float32)

print(f"\nComputing RDMs: {n_times} timesteps x {N_SAMPLES} samples...")
for t_idx in range(n_times):
    H_t = hidden_states[:, t_idx, :]   # [n_test, 64]
    for s in range(N_SAMPLES):
        cat_patterns = np.zeros((n_cats, H_t.shape[1]))
        for c_idx, cat in enumerate(categories):
            idx    = cat_trial_indices[cat]
            chosen = np.random.choice(idx, size=actual_navg, replace=False)
            cat_patterns[c_idx] = H_t[chosen].mean(axis=0)
        rdm_samples[t_idx, s] = pdist(cat_patterns, metric="correlation")
    if t_idx % 5 == 0:
        print(f"  t={t_idx+1}/{n_times} ({decoding_times[t_idx]:.0f}ms)")

rdm_mean    = rdm_samples.mean(axis=1)
rdm_std     = rdm_samples.std(axis=1)
rdm_mean_sq = np.array([squareform(rdm_mean[t]) for t in range(n_times)])
rdm_std_sq  = np.array([squareform(rdm_std[t])  for t in range(n_times)])
print(f"\nRDMs shape: {rdm_mean_sq.shape}  [n_times, n_cats, n_cats]")

# ================================================================== save
out = dict(
    rdms       = rdm_mean_sq,
    rdms_std   = rdm_std_sq,
    times      = decoding_times.astype(float),
    categories = categories,
    cfg        = dict(
        run_name=run_name, fold=FOLD,
        signal=data_cfg["neural_data"],
        n_samples=N_SAMPLES, navg=actual_navg,
        source="GRU_hidden_state", hidden_dim=64,
        n_input_channels=n_input_channels,
        n_timesteps=n_times, model_path=pt_path,
        data_cfg=data_cfg,
    ),
)

savepath = os.path.join(SAVEDIR, f"{run_name}_GRU_hidden_fold{FOLD}_rdms.pkl")
with open(savepath, "wb") as f:
    pkl.dump(out, f)

print(f"\nSaved to: {savepath}")
print("Done. Load with rdm_sources.load_gru_hidden_rdm()")