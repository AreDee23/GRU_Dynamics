import os
import pickle as pkl
import numpy as np
import torch
from os import path
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from ephyslib import crossvalidation
from ephyslib.decoding.torch_util import LabelEncoder, TrialDataset
from ephyslib.decoding.rnn import GRU_Decoder

from macaquethings.data_util.load_data import load_data, cli_data_parser
from macaquethings.data_util.process_data import process_data

import argparse
import yaml

# ============================================================
# CONFIG
# ============================================================
# IMPORTANT: these defaults must be overridden via CLI to exactly match
# whatever data_cfg was used to train the specific ROI model you are
# loading. If they don't match, cv.split() below will silently produce
# different fold assignments than training used, and the resulting
# confusion matrices will be wrong even though the script runs fine.

data_cfg = dict(
    monkey="monkeyF",
    labels="category",
    baseline=0,
    session_ids=np.array([0, 1, 2, 3, 4, 5]),
    array_indices=np.arange(16) + 1,
    rois=np.array([3]),  # <-- CHECK THIS per ROI, override with --rois
    good_channel_threshold=0,
    session_ids_for_channel_selection=np.array([0, 1, 2, 3, 4, 5]),
    neural_data="lfp",
    dataset="allMUA",
    avg_time=10,
    standardize_data=1,
    trial_averaged=False,
)

data_cfg = cli_data_parser(data_cfg)

parser = argparse.ArgumentParser()
parser.add_argument("--model-dir", type=str, required=True)
parser.add_argument("--rnn-config", type=str, default="./config/rnn_decoder_config.yaml")
args, _ = parser.parse_known_args()

# ============================================================
# LOAD CONFIG
# ============================================================

with open(args.rnn_config) as f:
    rnn_cfg = yaml.safe_load(f)

seed = 42

cv = crossvalidation.ImageStratifiedShuffleSplit(5, random_state=seed)

# ============================================================
# LOAD DATA
# ============================================================

time, X, y, groups, im_number, sess_idx, info, data_strs, h5_handle = load_data(data_cfg)

X, groups = process_data(X, sess_idx, im_number, groups, data_cfg)

decode_times = np.arange(50, 250, 10)
time_mask = np.isin(time, decode_times)

X_seq = X[:, :, time_mask]           # trials, channels, time
X_seq = np.transpose(X_seq, (0, 2, 1))  # trials, time, channels

print("X sequence:", X_seq.shape)
print(f"n_trials={X_seq.shape[0]}  rois={data_cfg['rois']}  sessions={data_cfg['session_ids']}")

# ============================================================
# LABELS
# ============================================================

shared_label_encoder = LabelEncoder(y)
print("Label classes (order matters!):", shared_label_encoder.classes)

# ============================================================
# PATCH MODEL SIZE (unused for loading, kept for parity/reference)
# ============================================================

n_trials, n_time, n_channels = X_seq.shape

rnn_cfg["rnn_params"]["input_size"] = n_channels
rnn_cfg["classifier_params"]["out_features"] = len(np.unique(y))

# ============================================================
# LOAD MODELS AND EVALUATE
# ============================================================

all_confusions = []

for fold, (train_idx, test_idx) in enumerate(cv.split(X_seq, y, groups=groups)):

    print("\nFold", fold)
    print(f"  test_idx size: {len(test_idx)} (sanity-check this against your training logs)")

    candidates = [f for f in os.listdir(args.model_dir) if f.endswith(f"-fold_{fold}.pt")]
    if not candidates:
        raise FileNotFoundError(f"No checkpoint found for fold {fold} in {args.model_dir}")
    model_file = path.join(args.model_dir, candidates[0])

    print("Loading:", model_file)

    model = torch.load(model_file, map_location=rnn_cfg["device"], weights_only=False)
    model.eval()

    X_test = X_seq[test_idx]
    X_test = torch.tensor(X_test, dtype=torch.float32, device=rnn_cfg["device"])

    with torch.no_grad():
        outputs = model(X_test)

    # Defensive shape check: we NEED (batch, time, classes). If the model
    # only returns the final timestep (e.g. loss_at_last_timestep=True at
    # inference too), this will be (batch, classes) and everything downstream
    # is wrong. Fail loudly instead of silently producing bad output.
    if outputs.dim() == 2:
        raise RuntimeError(
            f"Model output is 2D {tuple(outputs.shape)} (batch, classes) — "
            "there is no time axis to build time-resolved confusion matrices from. "
            "Check whether GRU_Decoder returns per-timestep logits at inference "
            "regardless of loss_at_last_timestep."
        )
    elif outputs.dim() != 3:
        raise RuntimeError(f"Unexpected output shape {tuple(outputs.shape)}")

    predictions = torch.argmax(outputs, dim=-1).cpu().numpy()  # trials, time

    if predictions.shape[1] != len(decode_times):
        print(
            f"  WARNING: predictions have {predictions.shape[1]} timesteps, "
            f"expected {len(decode_times)} (len(decode_times)). "
            "Check alignment between decode_times and model output timesteps."
        )

    true_labels = y[test_idx]

    fold_cm = []
    for t in range(predictions.shape[1]):
        cm = confusion_matrix(true_labels, predictions[:, t], labels=shared_label_encoder.classes)
        fold_cm.append(cm)
    fold_cm = np.array(fold_cm)

    print("fold confusion:", fold_cm.shape)

    all_confusions.append(fold_cm)

# ============================================================
# SAVE FOR 1vsALL
# ============================================================

all_confusions = np.array(all_confusions)

print("FINAL CONFUSIONS:", all_confusions.shape)

results = {
    "confusion_matrices": all_confusions,
    "confusion matrix labels": shared_label_encoder.classes,
    "times": decode_times,
}

outfile = path.join(args.model_dir, "time_resolved_confusion_matrices.pkl")

with open(outfile, "wb") as f:
    pkl.dump(results, f)

print("Saved:", outfile)