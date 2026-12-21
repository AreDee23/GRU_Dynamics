import os
import sys
import glob
import pickle as pkl
import numpy as np
import torch
import pandas as pd
from scipy.spatial.distance import pdist, squareform

GRU_ROOT = "/share/klab/danthes/rdaubert/GRU"
sys.path.insert(0, "/share/klab/danthes/rdaubert/GRU/scripts")

from macaquethings.data_util.load_data import load_data
from macaquethings.data_util.process_data import process_data

# ================================================================== SETTINGS
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", type=str,
                    default="/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_50-250_loss_at_all_TS_IT",
                    help="path to rnn_decoding run directory")
args = parser.parse_args()

RUN_DIR = args.run_dir
SAVEDIR = "/share/klab/danthes/rdaubert/GRU/results/rdms"
META_CSV = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"
N_SAMPLES = 1000
NAVG = 10

os.makedirs(SAVEDIR, exist_ok=True)
np.random.seed(42)

run_name = os.path.basename(RUN_DIR.rstrip("/"))

# ================================================================== find all folds
pkl_files = glob.glob(f"{RUN_DIR}/*.pkl")
if not pkl_files:
    raise FileNotFoundError(f"No .pkl files found in {RUN_DIR}")
pkl_path = pkl_files[0]
save_dir = os.path.dirname(pkl_path)

pt_files = sorted(glob.glob(f"{save_dir}/model_fold_*.pt"))
fold_indices = [int(f.split("fold_")[1].split(".pt")[0]) for f in pt_files]
print(f"Found {len(fold_indices)} folds: {fold_indices}")

# ================================================================== load results (once)
with open(pkl_path, "rb") as f:
    res = pkl.load(f)

data_cfg = res["data_cfg"]
decode_cfg = res["decode_cfg"]
fold_splits = res["fold_splits"]
decoding_times = decode_cfg["decoding_times"]

print(f"\nDecoding times: {decoding_times[0]:.0f} to {decoding_times[-1]:.0f} ms "
      f"({len(decoding_times)} steps)")

# ================================================================== load data ONCE
print(f"\nLoading data via macaquethings load_data()...")
time, X, y, groups, im_number, sess_idx, info, data_strs, h5_handle = load_data(
    data_cfg, root=GRU_ROOT)
X, groups = process_data(X, sess_idx, im_number, groups, data_cfg)
print(f"X shape: {X.shape}  [trials, channels, time]")

assert len(im_number) == X.shape[0], "trial count changed in process_data"

# Select decoding timesteps
time_mask = np.isin(time, decoding_times)
n_found = time_mask.sum()
if n_found < len(decoding_times):
    print(f"WARNING: Only {n_found} of {len(decoding_times)} decoding times found.")
    decoding_times = time[time_mask]
else:
    print(f"OK: All {len(decoding_times)} decoding times found.")

X_seq = X[:, :, time_mask]  # [trials, channels, n_found]
X_seq = np.transpose(X_seq, (0, 2, 1))  # [trials, n_found, channels]

# Load metadata
meta = pd.read_csv(META_CSV)
id_to_cat = meta.set_index("im_id")["category"]
categories = np.sort(meta["category"].unique())
n_cats = len(categories)

# ================================================================== process each fold
for fold_idx in fold_indices:
    print(f"\n{'=' * 60}\nProcessing FOLD {fold_idx}\n{'=' * 60}")

    # Get test split for this fold
    train_idx, test_idx = fold_splits[fold_idx]
    X_test = X_seq[test_idx]
    im_test = im_number[test_idx]
    trial_cats = id_to_cat.loc[im_test].values

    print(f"Fold {fold_idx}: {len(train_idx)} train, {len(test_idx)} test trials")

    # Load model
    pt_path = os.path.join(save_dir, f"model_fold_{fold_idx}.pt")
    model = torch.load(pt_path, map_location="cpu", weights_only=False)
    model.eval()
    n_input_channels = model.input_proj[0].in_features
    print(f"Model loaded: {type(model).__name__} "
          f"(input={n_input_channels} channels, hidden=64)")

    # Extract hidden states
    hidden_states_list = []

    def gru_hook(module, input, output):
        # output[0] is the GRU output [batch, seq, hidden]
        hidden_states_list.append(output[0].detach().cpu().numpy())

    hook = model.gru.register_forward_hook(gru_hook)
    BATCH_SIZE = 256
    n_batches = int(np.ceil(len(X_test) / BATCH_SIZE))

    print(f"Extracting hidden states: {len(X_test)} trials, {n_batches} batches...")
    with torch.no_grad():
        for b in range(n_batches):
            start = b * BATCH_SIZE
            end = min((b + 1) * BATCH_SIZE, len(X_test))
            X_batch = torch.tensor(X_test[start:end], dtype=torch.float32)
            _ = model(X_batch)
            if b % 5 == 0:
                print(f"  batch {b + 1}/{n_batches}")

    hook.remove()
    hidden_states = np.concatenate(hidden_states_list, axis=0)
    print(f"Hidden states: {hidden_states.shape}")

    # Compute RDMs
    n_times = len(decoding_times)
    n_pairs = n_cats * (n_cats - 1) // 2

    cat_trial_indices = {cat: np.where(trial_cats == cat)[0] for cat in categories}
    min_trials = min(len(v) for v in cat_trial_indices.values())
    actual_navg = min(NAVG, min_trials)

    rdm_samples = np.zeros((n_times, N_SAMPLES, n_pairs), dtype=np.float32)

    print(f"Computing RDMs: {n_times} timesteps x {N_SAMPLES} samples...")
    for t_idx in range(n_times):
        H_t = hidden_states[:, t_idx, :]
        for s in range(N_SAMPLES):
            cat_patterns = np.zeros((n_cats, H_t.shape[1]))
            for c_idx, cat in enumerate(categories):
                idx = cat_trial_indices[cat]
                chosen = np.random.choice(idx, size=actual_navg, replace=False)
                cat_patterns[c_idx] = H_t[chosen].mean(axis=0)
            rdm_samples[t_idx, s] = pdist(cat_patterns, metric="correlation")
        if t_idx % 5 == 0:
            print(f"  t={t_idx + 1}/{n_times} ({decoding_times[t_idx]:.0f}ms)")

    rdm_mean = rdm_samples.mean(axis=1)
    rdm_std = rdm_samples.std(axis=1)
    rdm_mean_sq = np.array([squareform(rdm_mean[t]) for t in range(n_times)])
    rdm_std_sq = np.array([squareform(rdm_std[t]) for t in range(n_times)])

    # Save individual fold
    out = dict(
        rdms=rdm_mean_sq,
        rdms_std=rdm_std_sq,
        times=decoding_times.astype(float),
        categories=categories,
        cfg=dict(
            run_name=run_name, fold=fold_idx,
            signal=data_cfg["neural_data"],
            n_samples=N_SAMPLES, navg=actual_navg,
            source="GRU_hidden_state", hidden_dim=64,
            n_input_channels=n_input_channels,
            n_timesteps=n_times, model_path=pt_path,
        ),
    )

    savepath = os.path.join(SAVEDIR, f"{run_name}_GRU_hidden_fold{fold_idx}_rdms.pkl")
    with open(savepath, "wb") as f:
        pkl.dump(out, f)
    print(f"✓ Saved to: {savepath}")

print(f"\n✅ All {len(fold_indices)} folds extracted successfully!")

# ================================================================== average across folds
print(f"\n{'='*60}\nAveraging across {len(fold_indices)} folds\n{'='*60}")

fold_files = [os.path.join(SAVEDIR, f"{run_name}_GRU_hidden_fold{f}_rdms.pkl")
              for f in fold_indices]
missing = [p for p in fold_files if not os.path.exists(p)]
if missing:
    raise FileNotFoundError(f"Missing fold files: {missing}")

folds = []
for p in fold_files:
    with open(p, "rb") as f:
        folds.append(pkl.load(f))

all_rdms = np.stack([d["rdms"] for d in folds])          # [n_folds, n_times, n_cats, n_cats]
all_resample_sd = np.stack([d["rdms_std"] for d in folds])

averaged_out = {
    "rdms": all_rdms.mean(axis=0),                       # mean over folds
    "rdms_fold_sd": (all_rdms.std(axis=0, ddof=1)        # fold-to-fold variability
                     if len(folds) > 1 else np.zeros_like(all_rdms[0])),
    "rdms_resample_sd": all_resample_sd.mean(axis=0),    # sampling uncertainty
    "times": decoding_times.astype(float),
    "categories": categories,
    "n_folds": len(folds),
    "cfg": {
        "run_name": run_name,
        "signal": data_cfg["neural_data"],
        "n_samples": N_SAMPLES,
        "source": "GRU_hidden_state_averaged",
        "hidden_dim": 64,
        "navg_per_fold": [d["cfg"]["navg"] for d in folds],
    },
}

averaged_savepath = os.path.join(SAVEDIR, f"{run_name}_GRU_averaged_rdms.pkl")
with open(averaged_savepath, "wb") as f:
    pkl.dump(averaged_out, f)
print(f"\n✅ Saved averaged RDMs to: {averaged_savepath}")