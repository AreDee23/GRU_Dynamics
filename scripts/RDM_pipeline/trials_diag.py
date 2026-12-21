"""
make_trials_npz.py

Caches the raw GRU input and the process_data()-normalized input for
diagnostics.py. Arrays are saved as [trials, time, channels].
Also checks whether process_data() depends on post-onset samples.
"""

import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd

GRU_ROOT = "/share/klab/danthes/rdaubert/GRU"
RUN_DIR = f"{GRU_ROOT}/results/rnn_decoding/monkeyF_rnn_lfp_50-250_loss_at_all_TS_IT"
META_CSV = f"{GRU_ROOT}/datasets/stimulus_information.csv"
RDM_PKL = f"{GRU_ROOT}/results/rdms/IT_rdms_restandardized.pkl"
OUT_NPZ = f"{GRU_ROOT}/results/diagnostics/trials_input.npz"

sys.path.insert(0, f"{GRU_ROOT}/scripts")
from macaquethings.data_util.load_data import load_data
from macaquethings.data_util.process_data import process_data

os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)

# ---- config: same run file the extraction script uses
pkl_files = glob.glob(f"{RUN_DIR}/*.pkl")
if not pkl_files:
    raise FileNotFoundError(f"No .pkl in {RUN_DIR}")
with open(pkl_files[0], "rb") as f:
    data_cfg = pickle.load(f)["data_cfg"]
print("Run file:", pkl_files[0])

# ---- raw and processed input, same calls as extract_gru_rdms.py
time, X_raw, y, groups, im_number, sess_idx, info, data_strs, h5_handle = load_data(
    data_cfg, root=GRU_ROOT)
X_gru, _ = process_data(X_raw, sess_idx, im_number, groups, data_cfg)

print("X_raw:", X_raw.shape, "[trials, channels, time]")
print("X_gru:", X_gru.shape)
print("time:", time.min(), "to", time.max(), len(time), "samples")
assert len(im_number) == X_raw.shape[0] == X_gru.shape[0], "trial count changed"
assert X_raw.shape[2] == len(time), "time axis length does not match 'time'"

# ---- labels and category order
meta = pd.read_csv(META_CSV)
id_to_cat = meta.set_index("im_id")["category"]
labels = id_to_cat.loc[im_number].values.astype(str)

with open(RDM_PKL, "rb") as f:
    cats = [str(c) for c in pickle.load(f)["categories"]]

# ---- leak check: does process_data depend on post-onset samples?
pre = time <= 0
try:
    X_pre, _ = process_data(X_raw[:, :, pre], sess_idx, im_number, groups, data_cfg)
    if X_pre.shape == X_gru[:, :, pre].shape:
        diff = np.abs(X_gru[:, :, pre] - X_pre)
        print(f"\nLeak check: max abs diff = {diff.max():.4g}, "
              f"relative = {diff.max() / np.abs(X_pre).max():.4g}")
        print("  near 0: no post-onset dependence; clearly > 0: normalization uses the window")
    else:
        print(f"\nLeak check skipped: output shape {X_pre.shape} != {X_gru[:, :, pre].shape}")
except Exception as e:
    print(f"\nLeak check failed: {e}")

# ---- save as [trials, time, channels]
np.savez(
    OUT_NPZ,
    X_raw=np.transpose(X_raw, (0, 2, 1)).astype(np.float32),
    X_gru=np.transpose(X_gru, (0, 2, 1)).astype(np.float32),
    times=np.asarray(time, dtype=float),
    labels=np.asarray(labels).astype(str),
    sessions=np.asarray(sess_idx),
    cats=np.asarray(cats).astype(str),
)
h5_handle.close()
print("\nSaved:", OUT_NPZ)