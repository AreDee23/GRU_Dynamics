"""
compute_confusion_matrices.py (FIXED)
---------------------------------------
Computes time-resolved confusion matrices for a trained GRU decoder,
for each CV fold.

THE BUG THIS FIXES:
The previous version hand-typed a guessed `data_cfg` at the top of the
script and reconstructed fold splits by calling cv.split() fresh, hoping
this reproduced the exact same channels/preprocessing/splits used during
training. If ANY setting (good_channel_threshold, rois, array_indices,
session_ids, ...) didn't exactly match what was used at training time,
X_test would silently be built from the wrong channels/trials, and/or
test_idx would not match the model's actual held-out trials. This
produced confusion matrices with raw accuracy pinned at chance
(~1% for 100 classes) and predictions collapsing onto 1-2 classes --
i.e. the model was being evaluated on data it was never validated
against, with no way to detect the mismatch from the script itself.

THE FIX:
Just like extract_gru_rdms.py already does correctly, this version loads
the ACTUAL data_cfg and the ACTUAL fold_splits directly from the run's
saved results .pkl (produced by rnn_decoding.py at training time), rather
than reconstructing/guessing them. This guarantees the same channels,
preprocessing, and train/test split the model was actually trained and
validated with.

Usage:
    python compute_confusion_matrices.py --model-dir results/rnn_decoding/monkeyF_rnn_lfp_bigT_IT
    python compute_confusion_matrices.py --model-dir results/rnn_decoding/monkeyF_rnn_lfp_bigT_V1
    python compute_confusion_matrices.py --model-dir results/rnn_decoding/monkeyF_rnn_lfp_bigT_V4

Output:
    <model-dir>/time_resolved_confusion_matrices.pkl
        confusion_matrices        : [n_folds, n_times, n_classes, n_classes]
        confusion matrix labels   : [n_classes]
        times                     : [n_times]
"""

import os
import glob
import pickle as pkl
import numpy as np
import torch
from os import path
from sklearn.metrics import confusion_matrix

from ephyslib.decoding.torch_util import LabelEncoder

import argparse
import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--model-dir", type=str, required=True)
parser.add_argument("--rnn-config", type=str, default="./config/rnn_decoder_config.yaml")
args = parser.parse_args()

with open(args.rnn_config) as f:
    rnn_cfg = yaml.safe_load(f)

# ============================================================
# LOAD TRAINING RESULTS -- data_cfg, decode_cfg, fold_splits come from
# HERE, not from a hand-typed guess. This is the actual fix.
# ============================================================

pkl_files = glob.glob(f"{args.model_dir}/*.pkl")
# exclude any previously-generated output files from this script/the
# converter, in case they're sitting in the same directory from an
# earlier (broken) run
pkl_files = [p for p in pkl_files
             if path.basename(p) not in ("time_resolved_confusion_matrices.pkl",
                                          "balanced_accuracy.pkl")]
assert len(pkl_files) == 1, (
    f"Expected exactly 1 training-results .pkl in {args.model_dir}, found: {pkl_files}. "
    f"Can't unambiguously determine which one has the real data_cfg/fold_splits."
)
results_pkl_path = pkl_files[0]
print(f"Loading training results (data_cfg + fold_splits): {results_pkl_path}")

with open(results_pkl_path, "rb") as f:
    train_res = pkl.load(f)

for required_key in ("data_cfg", "decode_cfg", "fold_splits"):
    if required_key not in train_res:
        raise KeyError(
            f"'{results_pkl_path}' is missing '{required_key}'. This script requires "
            f"the actual training-time config and fold splits to correctly reproduce "
            f"the model's train/test split -- reconstructing these by hand is exactly "
            f"the bug this script previously had. Check what rnn_decoding.py actually "
            f"saves into its results pkl."
        )

data_cfg    = train_res["data_cfg"]
decode_cfg  = train_res["decode_cfg"]
fold_splits = train_res["fold_splits"]     # list of (train_idx, test_idx) per fold, as used at training time
n_folds     = len(fold_splits)

print(f"data_cfg (from training)  : {data_cfg}")
print(f"decode_cfg (from training): {decode_cfg}")
print(f"n_folds: {n_folds}")

decode_times = np.asarray(decode_cfg["decoding_times"])

# ============================================================
# LOAD DATA -- using the REAL data_cfg from training
# ============================================================

from macaquethings.data_util.load_data import load_data
from macaquethings.data_util.process_data import process_data

time, X, y, groups, im_number, sess_idx, info, data_strs, h5_handle = load_data(data_cfg)
X, groups = process_data(X, sess_idx, im_number, groups, data_cfg)

# cast decode_times to float64 to match h5 time dtype before isin --
# same dtype gotcha flagged in extract_gru_rdms.py
time_mask = np.isin(time, decode_times.astype(np.float64))
n_found = time_mask.sum()
if n_found < len(decode_times):
    print(f"WARNING: only {n_found}/{len(decode_times)} decode_times found in data; "
          f"filtering decode_times to match actual data timesteps.")
    decode_times = time[time_mask]

X_seq = X[:, :, time_mask]              # trials, channels, time
X_seq = np.transpose(X_seq, (0, 2, 1))  # trials, time, channels

print(f"X sequence: {X_seq.shape}  [trials, time, channels]")
print(f"n_trials={X_seq.shape[0]}  rois={data_cfg['rois']}  sessions={data_cfg['session_ids']}")

# ============================================================
# LABELS
# ============================================================

shared_label_encoder = LabelEncoder(y)
print("Label classes (order matters!):", shared_label_encoder.classes)

# ============================================================
# LOAD MODELS AND EVALUATE, USING THE REAL fold_splits
# ============================================================

all_confusions = []

for fold in range(n_folds):
    train_idx, test_idx = fold_splits[fold]
    print(f"\nFold {fold}: {len(train_idx)} train, {len(test_idx)} test trials "
          f"(from saved training fold_splits, NOT reconstructed)")

    candidates = [f for f in os.listdir(args.model_dir) if f.endswith(f"-fold_{fold}.pt")]
    if not candidates:
        raise FileNotFoundError(f"No checkpoint found for fold {fold} in {args.model_dir}")
    model_file = path.join(args.model_dir, candidates[0])
    print("Loading:", model_file)

    model = torch.load(model_file, map_location=rnn_cfg["device"], weights_only=False)
    model.eval()

    # sanity check: does the data's channel count match what this model expects?
    expected_channels = model.input_proj[0].in_features
    actual_channels = X_seq.shape[2]
    if expected_channels != actual_channels:
        raise RuntimeError(
            f"[fold {fold}] Channel mismatch: model expects {expected_channels} channels, "
            f"data has {actual_channels}. Since data_cfg was loaded directly from the "
            f"training results, this suggests load_data()/process_data() behavior has "
            f"changed since training, or the wrong results .pkl is being used."
        )

    X_test = X_seq[test_idx]
    X_test = torch.tensor(X_test, dtype=torch.float32, device=rnn_cfg["device"])

    with torch.no_grad():
        outputs = model(X_test)

    if outputs.dim() == 2:
        raise RuntimeError(
            f"[fold {fold}] Model output is 2D {tuple(outputs.shape)} (batch, classes) -- "
            "no time axis to build time-resolved confusion matrices from. Check whether "
            "GRU_Decoder returns per-timestep logits at inference regardless of "
            "loss_at_last_timestep."
        )
    elif outputs.dim() != 3:
        raise RuntimeError(f"[fold {fold}] Unexpected output shape {tuple(outputs.shape)}")

    predictions = torch.argmax(outputs, dim=-1).cpu().numpy()  # trials, time

    if predictions.shape[1] != len(decode_times):
        print(f"  WARNING: predictions have {predictions.shape[1]} timesteps, "
              f"expected {len(decode_times)}.")

    true_labels = y[test_idx]

    # CRITICAL: predictions are integer class indices from argmax, but
    # true_labels are category name STRINGS. Comparing them directly
    # (int vs str) can never match, which silently forces accuracy to
    # ~0% regardless of whether the model/data are actually correct.
    # Must convert predictions back to label strings first.
    predictions_as_labels = np.array(
        [[shared_label_encoder.classes[int(p)] for p in predictions[:, t]]
         for t in range(predictions.shape[1])]
    ).T   # -> [trials, time], dtype=str, aligned with predictions

    # quick per-fold raw-accuracy sanity print, so a broken fold is caught
    # immediately instead of silently propagating into saved output
    mid_t = predictions.shape[1] // 2
    raw_acc_mid = (predictions_as_labels[:, mid_t] == true_labels).mean()
    print(f"  [sanity check] raw accuracy at mid-timepoint: {raw_acc_mid*100:.2f}% "
          f"(chance = {100/len(shared_label_encoder.classes):.2f}%)")
    if raw_acc_mid < 1.5 / len(shared_label_encoder.classes):
        print(f"  *** WARNING: raw accuracy near chance for fold {fold} -- "
              f"something is still wrong. Do not trust this fold's confusion matrix. ***")

    fold_cm = []
    for t in range(predictions.shape[1]):
        cm = confusion_matrix(true_labels, predictions_as_labels[:, t], labels=shared_label_encoder.classes)
        fold_cm.append(cm)
    fold_cm = np.array(fold_cm)
    print(f"  fold confusion matrix shape: {fold_cm.shape}")

    all_confusions.append(fold_cm)

# ============================================================
# SAVE
# ============================================================

all_confusions = np.array(all_confusions)
print(f"\nFINAL CONFUSIONS: {all_confusions.shape}")

results = {
    "confusion_matrices": all_confusions,
    "confusion matrix labels": shared_label_encoder.classes,
    "times": decode_times,
}

outfile = path.join(args.model_dir, "time_resolved_confusion_matrices.pkl")
with open(outfile, "wb") as f:
    pkl.dump(results, f)

print(f"Saved: {outfile}")