"""
sanity_check_bigT_deep.py
---------------------------
Deeper diagnostic for a bigT run that's still near-chance after fixing
the fold-split and label-string bugs. Loads data_cfg/fold_splits from
the ACTUAL training results pkl (same pattern as the fixed confusion
matrix script), then for one fold/timepoint:

  1. Reports X_test stats (mean/std/nan) -- catches data mismatches
  2. Reports the RANK of the true class among the model's own output
     logits, averaged over many test trials. If the model has ANY
     information about the correct category, the true class should
     rank better than random (mean rank << 50/100) even if raw argmax
     accuracy is low. If mean rank is ~50 (pure chance), the model
     genuinely has no signal for this data -- not a labeling bug.
  3. Reports how many distinct classes get predicted (argmax) across
     a batch -- collapse onto 1-2 classes signals degenerate input.

Usage:
    python sanity_check_bigT_deep.py --model-dir results/rnn_decoding/monkeyF_rnn_lfp_bigT_IT --fold 0
"""

import argparse
import glob
import pickle as pkl
import numpy as np
import torch
import yaml
from os import path

from ephyslib.decoding.torch_util import LabelEncoder
from macaquethings.data_util.load_data import load_data
from macaquethings.data_util.process_data import process_data

parser = argparse.ArgumentParser()
parser.add_argument("--model-dir", type=str, required=True)
parser.add_argument("--rnn-config", type=str, default="./config/rnn_decoder_config.yaml")
parser.add_argument("--fold", type=int, default=0)
args, _ = parser.parse_known_args()

with open(args.rnn_config) as f:
    rnn_cfg = yaml.safe_load(f)

# ---- load ACTUAL training config/splits, same as the fixed confusion script
pkl_files = [p for p in glob.glob(f"{args.model_dir}/*.pkl")
             if path.basename(p) not in ("time_resolved_confusion_matrices.pkl", "balanced_accuracy.pkl")]
assert len(pkl_files) == 1, f"Expected 1 training pkl, found: {pkl_files}"
with open(pkl_files[0], "rb") as f:
    train_res = pkl.load(f)

data_cfg    = train_res["data_cfg"]
decode_cfg  = train_res["decode_cfg"]
fold_splits = train_res["fold_splits"]
decode_times = np.asarray(decode_cfg["decoding_times"])

print(f"Loaded training config from: {pkl_files[0]}")
print(f"data_cfg: {data_cfg}")

# ---- load data
time, X, y, groups, im_number, sess_idx, info, data_strs, h5_handle = load_data(data_cfg)
X, groups = process_data(X, sess_idx, im_number, groups, data_cfg)

time_mask = np.isin(time, decode_times.astype(np.float64))
if time_mask.sum() < len(decode_times):
    decode_times = time[time_mask]

X_seq = X[:, :, time_mask]
X_seq = np.transpose(X_seq, (0, 2, 1))
print(f"X_seq: {X_seq.shape}  [trials, time, channels]")
print(f"X_seq stats: mean={X_seq.mean():.4f}  std={X_seq.std():.4f}  "
      f"nan_frac={np.isnan(X_seq).mean():.4f}")

shared_label_encoder = LabelEncoder(y)

# ---- load model for this fold
train_idx, test_idx = fold_splits[args.fold]
candidates = [f for f in __import__("os").listdir(args.model_dir) if f.endswith(f"-fold_{args.fold}.pt")]
assert len(candidates) >= 1, f"No checkpoint for fold {args.fold}"
if len(candidates) > 1:
    print(f"WARNING: multiple checkpoints matched fold_{args.fold}: {candidates} -- using first one")
model_file = path.join(args.model_dir, candidates[0])
print(f"\nLoading model: {model_file}")

model = torch.load(model_file, map_location="cpu", weights_only=False)
model.eval()

expected_channels = model.input_proj[0].in_features
print(f"Model expects {expected_channels} channels, data has {X_seq.shape[2]} "
      f"({'OK' if expected_channels == X_seq.shape[2] else '*** MISMATCH ***'})")

X_test = X_seq[test_idx]
true_labels = y[test_idx]
print(f"\nFold {args.fold}: {len(test_idx)} test trials")
print(f"X_test stats: mean={X_test.mean():.4f}  std={X_test.std():.4f}")

X_test_t = torch.tensor(X_test, dtype=torch.float32, device="cpu")
with torch.no_grad():
    outputs = model(X_test_t)   # [trials, time, classes]
print(f"outputs shape: {tuple(outputs.shape)}")

label_to_idx = {lab: i for i, lab in enumerate(shared_label_encoder.classes)}
true_idx = np.array([label_to_idx[lab] for lab in true_labels])   # [trials]

n_classes = outputs.shape[-1]
print(f"\nn_classes = {n_classes}, random-guess mean rank would be ~{n_classes/2:.1f}")

for t_check in [len(decode_times)//4, len(decode_times)//2, 3*len(decode_times)//4]:
    logits_t = outputs[:, t_check, :].cpu().numpy()   # [trials, classes]

    # rank of the true class among all classes' logits, per trial
    # rank 0 = model's top pick was correct; rank 99 = model ranked
    # true class dead last
    order = np.argsort(-logits_t, axis=1)              # descending logit order
    ranks = np.array([np.where(order[i] == true_idx[i])[0][0] for i in range(len(true_idx))])
    mean_rank = ranks.mean()

    preds = np.argmax(logits_t, axis=1)
    n_unique_preds = len(np.unique(preds))
    top_pred, top_count = np.unique(preds, return_counts=True)
    dominant_frac = top_count.max() / len(preds)

    argmax_acc = (preds == true_idx).mean()

    print(f"\n--- t={decode_times[t_check]:.0f}ms ---")
    print(f"  mean rank of true class: {mean_rank:.2f}  (chance ~{n_classes/2:.1f}, "
          f"perfect=0)")
    print(f"  argmax accuracy: {argmax_acc*100:.2f}%  (chance={100/n_classes:.2f}%)")
    print(f"  unique classes predicted: {n_unique_preds}/{n_classes} across {len(preds)} trials")
    print(f"  most-predicted class share: {dominant_frac*100:.1f}% of all trials")

print("\nInterpretation:")
print("  - mean rank ~50 (chance) at ALL timepoints -> model has NO information")
print("    about true category for this data. Since config/labels/channels now")
print("    check out, this suggests either: (a) this specific bigT run's model")
print("    genuinely didn't learn anything (check training loss curves/logs for")
print("    this run), or (b) there's still a data mismatch we haven't found yet.")
print("  - mean rank well below chance (e.g. <30) even with low argmax accuracy")
print("    -> model DOES have partial signal, just not enough for top-1 -- more")
print("    consistent with a genuinely weak-but-real decoder than a total bug.")
print("  - most-predicted class share >> 1/n_classes -> collapse onto few classes,")
print("    suggests degenerate/uninformative input reaching the model.")