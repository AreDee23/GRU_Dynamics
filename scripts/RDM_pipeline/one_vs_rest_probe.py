"""
one_vs_rest_probe.py
--------------------
Per-group one-vs-rest linear probe on neural (LFP) responses for one area.

For each semantic group and each time bin:
  - binary label: trial belongs to a member category (1) or not (0)
  - standardize features on the training fold only
  - logistic regression with class_weight="balanced"
  - score on held-out trials: balanced accuracy (chance = 0.5) and ROC AUC

Uses the same data settings and CV split (ImageStratifiedShuffleSplit(5, seed 42))
as rnn_decoding.py, so the folds match the decoder analysis.

Usage:
    python one_vs_rest_probe.py --area IT --decode-time-first=-50 --decode-time-last=350
"""

import argparse
import os
import pickle as pkl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from ephyslib import crossvalidation
from macaquethings.data_util.load_data import cli_data_parser, load_data
from macaquethings.data_util.process_data import process_data

# ============================================================ SETTINGS
BASE_DIR = "/share/klab/danthes/rdaubert/GRU"
META_CSV = f"{BASE_DIR}/datasets/stimulus_information.csv"
OUTPUT_DIR = f"{BASE_DIR}/results/one_vs_rest_probe"
SEED = 42
N_FOLDS = 5
C_REG = 1.0          # logistic regression inverse regularization strength
MIN_POS_CATS = 2     # skip groups with fewer member categories than this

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
parser.add_argument("--out-name", type=str, default=None)
args, _ = parser.parse_known_args()

if args.out_name is None:
    args.out_name = f"ovr_probe_{args.area}"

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
print(f"AREA: {args.area}")
print(data_cfg)


# ============================================================ GROUPS
# Same definitions as 1vsAllAnalysis.py. Keep the two in sync.
def build_semantic_groups(meta):
    m = meta

    def cats(mask):
        return sorted(m.loc[mask, "category"].unique().tolist())

    groups = {
        "mammals": cats((m.mammal == 1) & (m.human == 0)),
        "humans": cats(m.human == 1),
        "human_face": cats(m.human_face == 1),
        "non_mammal_animals": cats((m.animal == 1) & (m.mammal == 0)),
        "fruits": cats(m.fruit == 1),
        "vegetables": cats(m.vegetable == 1),
        "other_food": cats((m.food == 1) & (m.fruit == 0) & (m.vegetable == 0)),
        "plants": cats((m.plants == 1) & (m.food == 0)),
        "natural_other": cats((m.natural == 1) & (m.food == 0) & (m.plants == 0) & (m.animate == 0)),
        "vehicles": cats(m.vehicles == 1),
        "furniture": cats(m.furniture == 1),
        "tools": cats(m.tools == 1),
    }
    return {k: v for k, v in groups.items() if len(v) > 0}


# ============================================================ LOAD DATA
time, X, y, groups, im_number, sess_idx, info, data_strs, h5_handle = load_data(data_cfg)
X, groups = process_data(X, sess_idx, im_number, groups, data_cfg)

target_times = np.arange(args.decode_time_first, args.decode_time_last, args.decode_time_step)
time_mask = np.isin(time, target_times)
times = time[time_mask]
Xw = X[:, :, time_mask]              # [trials, channels, time]
y = np.asarray(y)
n_trials, n_channels, n_times = Xw.shape
print(f"Xw: {Xw.shape} (trials x channels x time), {len(np.unique(y))} categories")

meta = pd.read_csv(META_CSV)
semantic_groups = build_semantic_groups(meta)
present = set(np.unique(y))
semantic_groups = {g: [c for c in cats if c in present] for g, cats in semantic_groups.items()}
semantic_groups = {g: c for g, c in semantic_groups.items() if len(c) >= MIN_POS_CATS}
print(f"{len(semantic_groups)} groups with >= {MIN_POS_CATS} member categories present")

# ============================================================ CV SPLITS (same as rnn_decoding.py)
cv = crossvalidation.ImageStratifiedShuffleSplit(N_FOLDS, random_state=SEED)
splits = list(cv.split(Xw, y, groups=groups))

# ============================================================ PROBE
results = {}
rows = []

for group, members in semantic_groups.items():
    ba = np.full((N_FOLDS, n_times), np.nan)
    auc = np.full((N_FOLDS, n_times), np.nan)
    pos_frac_test = np.zeros(N_FOLDS)

    for f, (tr, te) in enumerate(splits):
        pos_tr = np.isin(y[tr], members).astype(int)
        pos_te = np.isin(y[te], members).astype(int)
        pos_frac_test[f] = pos_te.mean()

        # skip degenerate folds (only one class in training or test)
        if pos_tr.min() == pos_tr.max() or pos_te.min() == pos_te.max():
            continue

        X_tr_all = Xw[tr]
        X_te_all = Xw[te]

        for t in range(n_times):
            X_tr = X_tr_all[:, :, t]
            X_te = X_te_all[:, :, t]

            scaler = StandardScaler().fit(X_tr)       # fit on training fold only
            clf = LogisticRegression(C=C_REG, class_weight="balanced", max_iter=2000)
            clf.fit(scaler.transform(X_tr), pos_tr)

            Xte_s = scaler.transform(X_te)
            ba[f, t] = balanced_accuracy_score(pos_te, clf.predict(Xte_s))
            auc[f, t] = roc_auc_score(pos_te, clf.decision_function(Xte_s))

    results[group] = dict(
        members=members,
        ba_per_fold=ba,           # [n_folds, n_times]
        auc_per_fold=auc,         # [n_folds, n_times]
        pos_frac_test=pos_frac_test,
    )

    with np.errstate(invalid="ignore"):
        ba_mean = np.nanmean(ba, axis=0)
        ba_sd = np.nanstd(ba, axis=0, ddof=1)
        auc_mean = np.nanmean(auc, axis=0)

    for t_i, t_ms in enumerate(times):
        rows.append(dict(
            group=group, time_ms=t_ms,
            balanced_acc_mean=ba_mean[t_i], balanced_acc_sd_folds=ba_sd[t_i],
            auc_mean=auc_mean[t_i],
            n_member_categories=len(members),
            mean_pos_fraction_test=pos_frac_test.mean(),
        ))

    if np.all(np.isnan(ba_mean)):
        print(f"{group:20s} no valid folds, skipped in summary")
    else:
        peak_i = int(np.nanargmax(ba_mean))
        print(f"{group:20s} n_cat={len(members):3d}  "
              f"peak BA={ba_mean[peak_i]:.3f} @ {times[peak_i]:.0f} ms  "
              f"pos_frac={pos_frac_test.mean():.2f}")

# ============================================================ SAVE
os.makedirs(OUTPUT_DIR, exist_ok=True)
out_base = os.path.join(OUTPUT_DIR, args.out_name)

df = pd.DataFrame(rows)
df.to_csv(f"{out_base}_curves.csv", index=False)

with open(f"{out_base}_results.pkl", "wb") as f:
    pkl.dump(dict(times=times, results=results, data_cfg=data_cfg,
                  area=args.area, seed=SEED, n_folds=N_FOLDS, C=C_REG,
                  data_strs=data_strs), f)

# ============================================================ PLOT
fig, ax = plt.subplots(figsize=(11, 6))
for group, sub in df.groupby("group", sort=False):
    ax.plot(sub["time_ms"], sub["balanced_acc_mean"], lw=2,
            label=f"{group} (n={sub['n_member_categories'].iloc[0]})")
    ax.fill_between(sub["time_ms"],
                    sub["balanced_acc_mean"] - sub["balanced_acc_sd_folds"],
                    sub["balanced_acc_mean"] + sub["balanced_acc_sd_folds"],
                    alpha=0.12)
ax.axhline(0.5, color="k", ls="--", lw=1, label="chance (0.5)")
ax.axvline(0, color="gray", ls=":", lw=1)
ax.set_xlabel("time (ms)")
ax.set_ylabel("balanced accuracy (member vs. rest)")
ax.set_title(f"{args.area}: one-vs-rest linear probe on neural responses "
             "(band = SD across 5 CV folds)", fontsize=10)
ax.legend(fontsize=7, ncol=2, loc="upper left")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{out_base}_curves.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"\nSaved: {out_base}_curves.csv, _results.pkl, _curves.png")ls