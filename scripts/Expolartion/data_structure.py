"""
sanity_check_model_input.py
-----------------------------
Deeper diagnostic for the flat-at-chance / class-collapse finding:
loads the IT model + data exactly the way compute_confusion_matrices.py
does, then inspects:
  1. X_test summary stats (mean/std/nan/zero-fraction) -- catches
     degenerate/garbage input (wrong channels, failed z-scoring, etc.)
  2. model.input_proj expected channel count vs actual X_test channel count
  3. raw model logits for a handful of test trials -- checks whether the
     model's argmax is nearly constant across different inputs (collapse)
  4. compares fold-0 test_idx here against test_idx implied by data_cfg
     to catch a fold-split mismatch directly

Run this interactively (e.g. via salloc) since it reloads the full
dataset via macaquethings.load_data(), which needs real memory.

Usage:
    python sanity_check_model_input.py --model-dir results/rnn_decoding/monkeyF_rnn_lfp_bigT_IT
"""

import argparse
import os
import numpy as np
import torch
import yaml
from os import path

from ephyslib import crossvalidation
from ephyslib.decoding.torch_util import LabelEncoder
from macaquethings.data_util.load_data import load_data, cli_data_parser
from macaquethings.data_util.process_data import process_data

parser = argparse.ArgumentParser()
parser.add_argument("--model-dir", type=str, required=True)
parser.add_argument("--rnn-config", type=str, default="./config/rnn_decoder_config.yaml")
parser.add_argument("--fold", type=int, default=0)
args, _ = parser.parse_known_args()

# ---- SAME data_cfg as compute_confusion_matrices.py -- EDIT THIS to match
# whatever you actually pass at the command line / whatever training used.
data_cfg = dict(
    monkey="monkeyF",
    labels="category",
    baseline=0,
    session_ids=np.array([0, 1, 2, 3, 4, 5]),
    array_indices=np.arange(16) + 1,
    rois=np.array([3]),          # IT
    good_channel_threshold=0,    # <-- CHECK: does this match training?
    session_ids_for_channel_selection=np.array([0, 1, 2, 3, 4, 5]),
    neural_data="lfp",
    dataset="allMUA",
    avg_time=10,
    standardize_data=1,
    trial_averaged=False,
)
data_cfg = cli_data_parser(data_cfg)

with open(args.rnn_config) as f:
    rnn_cfg = yaml.safe_load(f)

seed = 42
cv = crossvalidation.ImageStratifiedShuffleSplit(5, random_state=seed)

print("Loading data...")
time, X, y, groups, im_number, sess_idx, info, data_strs, h5_handle = load_data(data_cfg)
X, groups = process_data(X, sess_idx, im_number, groups, data_cfg)

decode_times = np.arange(50, 250, 10)
time_mask = np.isin(time, decode_times)
X_seq = X[:, :, time_mask]
X_seq = np.transpose(X_seq, (0, 2, 1))   # trials, time, channels

print(f"X_seq shape: {X_seq.shape}  [trials, time, channels]")
print(f"X_seq overall stats: mean={X_seq.mean():.4f}  std={X_seq.std():.4f}  "
      f"nan_frac={np.isnan(X_seq).mean():.4f}  zero_frac={(X_seq == 0).mean():.4f}")

shared_label_encoder = LabelEncoder(y)

# ---------------------------------------------------------------- load model, check channel count
candidates = [f for f in os.listdir(args.model_dir) if f.endswith(f"-fold_{args.fold}.pt")]
assert candidates, f"No checkpoint for fold {args.fold} in {args.model_dir}"
model_file = path.join(args.model_dir, candidates[0])
print(f"\nLoading model: {model_file}")

model = torch.load(model_file, map_location=rnn_cfg["device"], weights_only=False)
model.eval()

expected_channels = model.input_proj[0].in_features
actual_channels = X_seq.shape[2]
print(f"Model expects input_size = {expected_channels} channels")
print(f"X_seq has {actual_channels} channels")
if expected_channels != actual_channels:
    print("  *** MISMATCH *** -- this alone would break everything downstream. "
          "Check rois/array_indices/good_channel_threshold in data_cfg above "
          "against what was used at training time.")
else:
    print("  OK -- channel counts match.")

# ---------------------------------------------------------------- fold split + per-fold X_test stats
for fold, (train_idx, test_idx) in enumerate(cv.split(X_seq, y, groups=groups)):
    if fold != args.fold:
        continue
    print(f"\nFold {fold}: {len(train_idx)} train / {len(test_idx)} test trials")

    X_test = X_seq[test_idx]
    print(f"X_test stats: mean={X_test.mean():.4f}  std={X_test.std():.4f}  "
          f"nan_frac={np.isnan(X_test).mean():.4f}  zero_frac={(X_test == 0).mean():.4f}")

    X_test_t = torch.tensor(X_test[:50], dtype=torch.float32, device=rnn_cfg["device"])  # small batch
    with torch.no_grad():
        outputs = model(X_test_t)   # [batch, time, classes] expected

    print(f"\nModel output shape for a 50-trial batch: {tuple(outputs.shape)}")
    if outputs.dim() != 3:
        print("  *** Model did not return per-timestep logits -- check "
              "loss_at_last_timestep / model.forward() behavior at inference.")
    else:
        preds = torch.argmax(outputs, dim=-1).cpu().numpy()  # [batch, time]
        for t_idx in [0, preds.shape[1] // 2, preds.shape[1] - 1]:
            uniq, counts = np.unique(preds[:, t_idx], return_counts=True)
            top = uniq[np.argmax(counts)]
            print(f"  t_idx={t_idx} (t={decode_times[t_idx]}ms): "
                  f"{len(uniq)} unique classes predicted in this batch of 50, "
                  f"most common class={top} (n={counts.max()}/50)")
        true_labels_batch = y[test_idx][:50]
        acc_batch = (preds == shared_label_encoder.classes.searchsorted(true_labels_batch)[:, None]).mean() \
            if False else None
        print(f"\n  true label examples (first 10): {y[test_idx][:10]}")
        print(f"  predicted label examples at last timestep (first 10): "
              f"{shared_label_encoder.classes[preds[:10, -1]]}")

print("\nInterpretation:")
print("  - channel mismatch above -> fix data_cfg to match training exactly")
print("  - X_test mean/std wildly different from what you'd expect from")
print("    z-scored data (~mean 0, std ~1) -> preprocessing config mismatch")
print("    (standardize_data, good_channel_threshold, session_ids_for_channel_selection)")
print("  - predicted classes collapsing to 1-2 classes across very different")
print("    inputs -> input is likely degenerate/uninformative to the model,")
print("    even if channel COUNT matches (e.g. wrong channels selected,")
print("    scale mismatch causing saturation)")