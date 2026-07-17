"""
compute_rdms.py

Computes time-resolved RDMs at the category level (100x100) for each ROI
separately. Uses robust estimation: for each of N_SAMPLES, randomly selects
NAVG trials per category, averages them, then computes pairwise correlation
distance. Final RDM per timepoint is the mean over all samples.

Preprocessing (matches the paper exactly, two-stage standardization):
    1. Z-scored per channel, per session, over trials, at full time
       resolution (1ms) BEFORE binning.
    2. Averaged into 10ms bins.
    3. Re-standardized: z-scored a SECOND time, per channel, over trials,
       this time POOLED across all included sessions jointly (not split
       by session). This is the step the paper calls out separately:
       "we subsequently average recordings in sliding 10ms bins and
       subsequently re-standardize data jointly for data pooled from all
       included sessions for each monkey."



"""

import os
import pickle as pkl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # no display needed on HPC
from scipy.spatial.distance import pdist, squareform
import h5py
import wandb

# ================================================================== SETTINGS
H5_PATH    = "/datasets/monkeyF/allMUA.h5"
META_CSV   = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"
SAVEDIR    = "/share/klab/danthes/rdaubert/GRU/results/rdms"

SESSIONS   = np.array([0, 2, 3, 4, 5])   # skip session 1 (incomplete)
SIGNAL     = "lfp"                         # "lfp" or "mua"
N_SAMPLES  = 1000
NAVG       = 10
BIN_SIZE   = 10         # ms
TIME_START = -50        # ms
TIME_END   = 400        # ms
METRIC     = "correlation"


RUN_TAG    = "restandardized_1"   # set to "" for no suffix

ROI_IDS = {"V1": 1, "V4": 2, "IT": 3}

np.random.seed(42)
os.makedirs(SAVEDIR, exist_ok=True)

cfg = dict(
    sessions=SESSIONS.tolist(), signal=SIGNAL, n_samples=N_SAMPLES,
    navg=NAVG, bin_size=BIN_SIZE, time_start=TIME_START,
    time_end=TIME_END, metric=METRIC, h5_path=H5_PATH,
    zscore_per_channel_per_session=True,
    zscore_pooled_after_binning=True,
)

# ------------------------------------------------------------------ metadata
meta       = pd.read_csv(META_CSV)
categories = np.sort(meta["category"].unique())
n_cats     = len(categories)
id_to_cat  = meta.set_index("im_id")["category"]
print(f"Categories : {n_cats}")
print(f"Time range : {TIME_START} to {TIME_END} ms in {BIN_SIZE}ms bins")

# ------------------------------------------------------------------ load small arrays from h5
with h5py.File(H5_PATH, "r") as f:
    all_rois      = f["rois"][:]
    all_sess_idx  = f["sess_idx"][:]
    all_im_number = f["im_number"][:]
    all_time      = f["time"][:]

trial_idx = np.where(np.isin(all_sess_idx, SESSIONS))[0]
sess_idx  = all_sess_idx[trial_idx]
im_number = all_im_number[trial_idx]

time_idx  = np.where((all_time >= TIME_START) & (all_time <= TIME_END))[0]
time      = all_time[time_idx]

print(f"Trials     : {len(trial_idx)} (sessions {np.unique(sess_idx).tolist()})")
print(f"Timepoints : {len(time_idx)}  ({time[0]:.0f} to {time[-1]:.0f} ms)")

trial_cats = id_to_cat.loc[im_number].values


def zscore_per_channel_per_session(signal, sess_idx):
    """Z-score each channel's response over trials, separately per session.


    """
    z = np.empty_like(signal)
    for s in np.unique(sess_idx):
        mask = sess_idx == s
        sub  = signal[:, mask, :]                       # [ch, n_trials_s, time]
        mean = sub.mean(axis=1, keepdims=True)            # [ch, 1, time]
        std  = sub.std(axis=1, keepdims=True)              # [ch, 1, time]
        z[:, mask, :] = (sub - mean) / (std + 1e-8)
    return z


def zscore_pooled(signal):
    """Z-score each channel's response over trials, pooled across ALL
    sessions jointly (no session grouping). Used as the second
    re-standardization step, applied after binning, matching the paper:
    'we subsequently average recordings in sliding 10ms bins and
    subsequently re-standardize data jointly for data pooled from all
    included sessions for each monkey."""


    mean = signal.mean(axis=1, keepdims=True)   # [ch, 1, time_bins]
    std  = signal.std(axis=1, keepdims=True)    # [ch, 1, time_bins]
    return (signal - mean) / (std + 1e-8)


def rdm_to_image(rdm_sq, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(rdm_sq, cmap="RdBu_r", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="correlation distance")
    ax.set_title(title, fontsize=10)
    ticks = np.arange(0, n_cats, 10)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(categories[ticks], rotation=90, fontsize=6)
    ax.set_yticklabels(categories[ticks], fontsize=6)
    plt.tight_layout()
    img = wandb.Image(fig)
    plt.close(fig)
    return img


# ================================================================== per ROI
for roi_name, roi_id in ROI_IDS.items():
    fname    = f"{roi_name}_rdms" + (f"_{RUN_TAG}" if RUN_TAG else "") + ".pkl"
    savepath = os.path.join(SAVEDIR, fname)
    if os.path.exists(savepath):
        print(f"\n{roi_name}: {fname} already exists, skipping.")
        continue

    print(f"\n{'='*50}")
    print(f"Processing {roi_name} (ROI {roi_id})...")

    run = wandb.init(
        project="miniTHINGS_rdms",
        name=f"{roi_name}_rdms" + (f"_{RUN_TAG}" if RUN_TAG else ""),
        reinit=True,
        config={**cfg, "roi": roi_name, "roi_id": roi_id, "run_tag": RUN_TAG},
    )

    # ---------------------------------------------------------- load neural data
    channel_idx = np.where(all_rois == roi_id)[0]
    print(f"  channels: {len(channel_idx)}")
    print(f"  loading from h5...")
    with h5py.File(H5_PATH, "r") as f:
        signal = f[SIGNAL][channel_idx, :]        # [n_ch, 16478, 550]
    signal = signal[:, trial_idx, :]              # [n_ch, n_trials, 550]
    signal = signal[:, :, time_idx]               # [n_ch, n_trials, n_time]
    print(f"  signal shape: {signal.shape}  [channels, trials, time]")

    # ---------------------------------------------------------- z-score per channel per session
    print(f"  z-scoring per channel, per session, over trials...")
    signal = zscore_per_channel_per_session(signal, sess_idx)

    # ---------------------------------------------------------- time bins
    bin_centers = np.arange(TIME_START, TIME_END, BIN_SIZE)
    n_times = len(bin_centers)
    print(f"  {n_times} bins: {bin_centers[0]:.0f} to {bin_centers[-1]:.0f} ms")

    # bin the time axis FIRST: average each 10ms window -> [ch, trials, n_times]
    print(f"  binning into {BIN_SIZE}ms windows...")
    binned = np.empty((signal.shape[0], signal.shape[1], n_times), dtype=np.float32)
    for t_idx, t_center in enumerate(bin_centers):
        bin_mask = (time >= t_center - BIN_SIZE // 2) & (time < t_center + BIN_SIZE // 2)
        binned[:, :, t_idx] = signal[:, :, bin_mask].mean(axis=2)
    del signal   # raw unbinned signal no longer needed, free memory

    # re-standardize: z-score again, pooled across ALL sessions jointly
    # (matches paper: "...subsequently re-standardize data jointly for data
    # pooled from all included sessions for each monkey")
    print(f"  re-standardizing (pooled across sessions)...")
    binned = zscore_pooled(binned)

    # ---------------------------------------------------------- precompute
    cat_trial_indices = {cat: np.where(trial_cats == cat)[0] for cat in categories}
    min_trials  = min(len(v) for v in cat_trial_indices.values())
    actual_navg = min(NAVG, min_trials)
    if actual_navg < NAVG:
        print(f"  WARNING: min trials per cat = {min_trials}, using navg={actual_navg}")

    n_pairs     = n_cats * (n_cats - 1) // 2
    rdm_samples = np.zeros((n_times, N_SAMPLES, n_pairs), dtype=np.float32)

    # ---------------------------------------------------------- compute
    for t_idx, t_center in enumerate(bin_centers):
        X_bin = binned[:, :, t_idx].T   # [trials, channels]

        for s in range(N_SAMPLES):
            cat_patterns = np.zeros((n_cats, X_bin.shape[1]))
            for c_idx, cat in enumerate(categories):
                idx    = cat_trial_indices[cat]
                chosen = np.random.choice(idx, size=actual_navg, replace=False)
                cat_patterns[c_idx] = X_bin[chosen].mean(axis=0)
            rdm_samples[t_idx, s] = pdist(cat_patterns, metric=METRIC)

        if t_idx % 5 == 0:
            rdm_sq  = squareform(rdm_samples[t_idx].mean(axis=0))
            rdm_var = rdm_samples[t_idx].std(axis=0).mean()
            wandb.log({
                "timepoint_ms"      : float(t_center),
                "progress_pct"      : 100 * (t_idx + 1) / n_times,
                "rdm_variance"      : float(rdm_var),
                "mean_dissimilarity": float(rdm_sq.mean()),
                "rdm_image"         : rdm_to_image(
                    rdm_sq, f"{roi_name} RDM @ {t_center:.0f}ms"),
            }, step=t_idx)

        if t_idx % 10 == 0:
            print(f"  t={t_idx+1}/{n_times} ({t_center:.0f}ms)")

    # ---------------------------------------------------------- average
    rdm_mean    = rdm_samples.mean(axis=1)
    rdm_std     = rdm_samples.std(axis=1)
    rdm_mean_sq = np.array([squareform(rdm_mean[t]) for t in range(n_times)])
    rdm_std_sq  = np.array([squareform(rdm_std[t])  for t in range(n_times)])

    for kt in [-40, 0, 50, 100, 150, 200, 300]:
        idx = np.argmin(np.abs(bin_centers - kt))
        wandb.log({f"final_rdm_{kt}ms": rdm_to_image(
            rdm_mean_sq[idx], f"{roi_name} final RDM @ {bin_centers[idx]:.0f}ms")})

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(bin_centers, rdm_mean_sq.mean(axis=(1, 2)), color="steelblue", lw=2)
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("mean dissimilarity")
    ax.set_title(f"{roi_name} — mean RDM dissimilarity over time")
    plt.tight_layout()
    wandb.log({"dissimilarity_over_time": wandb.Image(fig)})
    plt.close(fig)

    out = dict(
        rdms       = rdm_mean_sq,
        rdms_std   = rdm_std_sq,
        times      = bin_centers,
        categories = categories,
        cfg        = cfg,
    )
    with open(savepath, "wb") as f:
        pkl.dump(out, f)
    print(f"  saved to {savepath}")

    wandb.finish()
    del binned, rdm_samples, rdm_mean, rdm_std
    print(f"  {roi_name} done.")

print("\nAll ROIs complete.")