"""
one_vs_rest_category.py
-----------------------
Per-category one-vs-rest linear probe on neural (LFP) responses for one area,
with a category-level permutation null and a familywise threshold across
categories and time.

For each category c and each time bin t:
  - binary label: trial is category c (1) or not (0)
  - standardize features on the training fold only
  - logistic regression with class_weight="balanced"
  - score on held-out trials: balanced accuracy (chance = 0.5) and ROC AUC

Null (per category, N_PERM draws):
  - the target is replaced by a random OTHER category (never c itself)
  - same folds, scaler, and classifier as the observed fit

Familywise threshold (across all categories and time bins):
  - for each permutation p, M_p = max over categories and time bins of the
    fold-averaged null curve, using null draw p for every category
  - threshold = 95th percentile of M_p
  - a (category, time) is significant if its observed BA exceeds the threshold

Same data settings and CV split (ImageStratifiedShuffleSplit(5, seed 42))
as rnn_decoding.py.

Usage:
    python one_vs_rest_category.py --area IT --decode-time-first=-50 --decode-time-last=350 --n-perm 20
"""

import argparse
import os
import pickle as pkl
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from ephyslib import crossvalidation
from macaquethings.data_util.load_data import cli_data_parser, load_data
from macaquethings.data_util.process_data import process_data

warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanmean on all-NaN slices

# ============================================================ SETTINGS
BASE_DIR = "/share/klab/danthes/rdaubert/GRU"
OUTPUT_DIR = f"{BASE_DIR}/results/one_vs_rest_category"
SEED = 42
N_FOLDS = 5
C_REG = 1.0
ALPHA = 0.05

# Index used by the data loader for each area (from roi_array_mapping)
ROI_INDEX = {"V1": 1, "V4": 2, "IT": 3}

# ============================================================ ARGS
# Named --area, not --roi: argparse treats --roi as a prefix of the loader's
# --rois flag and passes it through as an integer argument, which fails.
parser = argparse.ArgumentParser()
parser.add_argument("--area", choices=list(ROI_INDEX), required=True)
parser.add_argument("--decode-time-first", type=int, default=-50)
parser.add_argument("--decode-time-last", type=int, default=350)
parser.add_argument("--decode-time-step", type=int, default=10)
parser.add_argument("--n-perm", type=int, default=20,
                    help="null draws per category (use >= 200 for final results)")
parser.add_argument("--n-jobs", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
                    help="parallel workers, one category per task")
parser.add_argument("--out-name", type=str, default=None)
args, _ = parser.parse_known_args()

N_PERM = args.n_perm
if args.out_name is None:
    args.out_name = f"ovr_category_{args.area}"

# ============================================================ DATA CONFIG
data_cfg = dict(
    monkey="monkeyF",
    labels="category",
    baseline=0,
    session_ids=np.array([0, 1, 2, 3, 4, 5]),
    array_indices=np.arange(16) + 1,
    rois=np.array([ROI_INDEX[args.area]]),
    good_channel_threshold=1.5,
    session_ids_for_channel_selection=np.array([0, 1, 2, 3, 4, 5]),
    neural_data="lfp",
    dataset="allMUA",
    avg_time=None,
    standardize_data=1,
    trial_averaged=False,
)
data_cfg = cli_data_parser(data_cfg)
print(f"AREA: {args.area}  N_PERM: {N_PERM}  N_JOBS: {args.n_jobs}")
print(data_cfg)

# ============================================================ LOAD DATA
time, X, y, groups, im_number, sess_idx, info, data_strs, h5_handle = load_data(data_cfg)
X, groups = process_data(X, sess_idx, im_number, groups, data_cfg)

target_times = np.arange(args.decode_time_first, args.decode_time_last, args.decode_time_step)
time_mask = np.isin(time, target_times)
times = time[time_mask]
Xw = X[:, :, time_mask].astype(np.float32)    # [trials, channels, time]
del X
y = np.asarray(y)

categories = np.array(sorted(np.unique(y)))
C = len(categories)
n_times = Xw.shape[2]
print(f"Xw: {Xw.shape} (trials x channels x time), {C} categories")

cv = crossvalidation.ImageStratifiedShuffleSplit(N_FOLDS, random_state=SEED)
splits = list(cv.split(Xw, y, groups=groups))

# ============================================================ GLOBAL LABEL PERMUTATIONS
# One relabeling of ALL trials per permutation. Every category uses the same
# relabeling p, so the max over categories and time within p is a valid
# familywise statistic.
y_idx = np.searchsorted(categories, y)                              # category index per trial
rng = np.random.default_rng(SEED)
perm_idx = np.stack([rng.permutation(C) for _ in range(N_PERM)])    # [N_PERM, C]
y_null_idx = perm_idx[:, y_idx]                                     # [N_PERM, n_trials]


def fit_one_category(Xw, y_idx, y_null_idx, splits, ci):
    n_f, n_t, P = len(splits), Xw.shape[2], y_null_idx.shape[0]
    obs_ba = np.full((n_f, n_t), np.nan)
    obs_auc = np.full((n_f, n_t), np.nan)
    null_ba = np.full((n_f, P, n_t), np.nan)
    pos_frac = np.zeros(n_f)

    for f, (tr, te) in enumerate(splits):
        pos_tr = (y_idx[tr] == ci).astype(int)
        pos_te = (y_idx[te] == ci).astype(int)
        pos_frac[f] = pos_te.mean()
        obs_ok = pos_tr.min() != pos_tr.max() and pos_te.min() != pos_te.max()

        null_tr = [(y_null_idx[p, tr] == ci).astype(int) for p in range(P)]
        null_te = [(y_null_idx[p, te] == ci).astype(int) for p in range(P)]
        null_ok = [a.min() != a.max() and b.min() != b.max()
                   for a, b in zip(null_tr, null_te)]

        if not obs_ok and not any(null_ok):
            continue

        for t in range(n_t):
            Xtr = Xw[tr, :, t]
            Xte = Xw[te, :, t]
            scaler = StandardScaler().fit(Xtr)     # fit on training fold only
            Xtr_s = scaler.transform(Xtr)
            Xte_s = scaler.transform(Xte)

            if obs_ok:
                clf = LogisticRegression(C=C_REG, class_weight="balanced", max_iter=2000)
                clf.fit(Xtr_s, pos_tr)
                obs_ba[f, t] = balanced_accuracy_score(pos_te, clf.predict(Xte_s))
                obs_auc[f, t] = roc_auc_score(pos_te, clf.decision_function(Xte_s))

            for p in range(P):
                if not null_ok[p]:
                    continue
                clf = LogisticRegression(C=C_REG, class_weight="balanced", max_iter=2000)
                clf.fit(Xtr_s, null_tr[p])
                null_ba[f, p, t] = balanced_accuracy_score(null_te[p], clf.predict(Xte_s))

    return dict(obs_ba=obs_ba, obs_auc=obs_auc, null_ba=null_ba, pos_frac=pos_frac)

print(f"Fitting {C} categories with {args.n_jobs} workers...")
fits = Parallel(n_jobs=args.n_jobs, backend="loky", verbose=5)(
    delayed(fit_one_category)(Xw, y_idx, y_null_idx, splits, ci)
    for ci in range(C)
)
# ============================================================ SUMMARIES
obs_ba = np.stack([r["obs_ba"] for r in fits])          # [C, folds, T]
obs_auc = np.stack([r["obs_auc"] for r in fits])        # [C, folds, T]
null_ba = np.stack([r["null_ba"] for r in fits])        # [C, folds, P, T]
pos_frac = np.stack([r["pos_frac"] for r in fits])      # [C, folds]

obs_mean = np.nanmean(obs_ba, axis=1)                   # [C, T]
obs_sd = np.nanstd(obs_ba, axis=1, ddof=1)
auc_mean = np.nanmean(obs_auc, axis=1)

# fold-averaged null curves: [C, P, T]
null_curves = np.nanmean(null_ba, axis=1)
valid_perm = ~np.all(np.isnan(null_curves), axis=2)     # [C, P]
n_valid = valid_perm.sum(axis=1)                        # per category

# per-bin uncorrected p-values
p_unc = np.full((C, n_times), np.nan)
for ci in range(C):
    nc = null_curves[ci][valid_perm[ci]]                # [n_valid, T]
    if nc.shape[0] == 0 or np.all(np.isnan(obs_mean[ci])):
        continue
    p_unc[ci] = (1 + np.sum(nc >= obs_mean[ci][None, :], axis=0)) / (nc.shape[0] + 1)

# familywise threshold across categories and time:
# M_p = max over (category, time) of the null curve for permutation p
M = np.full(N_PERM, np.nan)
for p in range(N_PERM):
    vals = null_curves[:, p, :]
    if not np.all(np.isnan(vals)):
        M[p] = np.nanmax(vals)
M = M[~np.isnan(M)]
fw_thr = np.nanpercentile(M, 100 * (1 - ALPHA)) if len(M) else np.nan
sig = obs_mean > fw_thr

print(f"Familywise threshold (95th pct of max over categories x time, "
      f"{len(M)} valid perms): {fw_thr:.3f}")

# ============================================================ SAVE
os.makedirs(OUTPUT_DIR, exist_ok=True)
out_base = os.path.join(OUTPUT_DIR, args.out_name)

rows = []
summary = []
for ci, cat in enumerate(categories):
    nc = null_curves[ci][valid_perm[ci]]
    null_mean = np.nanmean(nc, axis=0) if nc.shape[0] else np.full(n_times, np.nan)
    null_q95 = np.nanpercentile(nc, 95, axis=0) if nc.shape[0] else np.full(n_times, np.nan)

    for t_i, t_ms in enumerate(times):
        rows.append(dict(
            category=cat, time_ms=t_ms,
            balanced_acc_mean=obs_mean[ci, t_i],
            balanced_acc_sd_folds=obs_sd[ci, t_i],
            auc_mean=auc_mean[ci, t_i],
            null_mean=null_mean[t_i],
            null_q95=null_q95[t_i],
            p_uncorrected=p_unc[ci, t_i],
            familywise_threshold=fw_thr,
            sig_familywise=bool(sig[ci, t_i]),
            pos_fraction_test=pos_frac[ci].mean(),
            n_valid_perm=int(n_valid[ci]),
        ))

    if np.all(np.isnan(obs_mean[ci])):
        summary.append(dict(category=cat, peak_BA=np.nan, peak_ms=np.nan,
                            n_sig_bins=0, first_sig_ms="none",
                            pos_fraction_test=pos_frac[ci].mean()))
        continue

    peak_i = int(np.nanargmax(obs_mean[ci]))
    sig_idx = np.where(sig[ci])[0]
    summary.append(dict(
        category=cat,
        peak_BA=round(float(obs_mean[ci, peak_i]), 3),
        peak_ms=float(times[peak_i]),
        n_sig_bins=int(len(sig_idx)),
        first_sig_ms=f"{times[sig_idx[0]]:.0f}" if len(sig_idx) else "none",
        pos_fraction_test=round(float(pos_frac[ci].mean()), 4),
    ))

df = pd.DataFrame(rows)
df.to_csv(f"{out_base}_curves.csv", index=False)
summary_df = pd.DataFrame(summary)
summary_df.to_csv(f"{out_base}_summary.csv", index=False)

with open(f"{out_base}_results.pkl", "wb") as f:
    pkl.dump(dict(
        times=times, categories=categories,
        obs_ba_per_fold=obs_ba, obs_auc_per_fold=obs_auc,
        null_ba_per_fold=null_ba, perm_idx=perm_idx,
        familywise_threshold=fw_thr, sig_familywise=sig,
        p_uncorrected=p_unc, pos_fraction_test=pos_frac,
        area=args.area, seed=SEED, n_folds=N_FOLDS, C=C_REG,
        n_perm=N_PERM, alpha=ALPHA, data_cfg=data_cfg, data_strs=data_strs,
    ), f)

# ============================================================ PLOT
# Fixed alphabetical row order (never sorted by onset or by peak).
fig, ax = plt.subplots(figsize=(11, max(8, 0.16 * C)))
vmax = np.nanpercentile(obs_mean, 99)
im = ax.imshow(obs_mean, aspect="auto", cmap="viridis", vmin=0.5, vmax=vmax,
               extent=[times[0], times[-1], C, 0], interpolation="nearest")
ci_s, ti_s = np.where(sig)
if len(ci_s):
    ax.scatter(times[ti_s], ci_s + 0.5, s=4, c="red", marker="s", linewidths=0,
               label=f"familywise sig. (alpha={ALPHA})")
    ax.legend(fontsize=7, loc="lower right")
ax.axvline(0, color="white", lw=0.8, ls="--")
ax.set_yticks(np.arange(C) + 0.5)
ax.set_yticklabels(categories, fontsize=4)
ax.set_xlabel("time (ms)")
ax.set_title(f"{args.area}: per-category one-vs-rest balanced accuracy "
             f"(alphabetical order; threshold {fw_thr:.3f})", fontsize=10)
plt.colorbar(im, ax=ax, label="balanced accuracy", shrink=0.5)
plt.tight_layout()
plt.savefig(f"{out_base}_heatmap.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"\nCategories with at least one familywise-significant bin: "
      f"{int((summary_df['n_sig_bins'] > 0).sum())} / {C}")
print(f"Saved: {out_base}_curves.csv, _summary.csv, _results.pkl, _heatmap.png")