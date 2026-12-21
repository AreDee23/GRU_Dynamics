
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from load_data import load_data

SAVEDIR  = "/share/klab/danthes/rdaubert/GRU/scripts/Visualizations/Vis_results"
SESSIONS = np.array([0, 2, 3, 4, 5])
SIGNAL   = "lfp"

META_CSV = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"
meta     = pd.read_csv(META_CSV)

# ------------------------------------------------------------------ settings
# Change this to any binary column in the CSV to compare two groups:
# e.g. "animate", "mammal", "human", "food", "artificial", "natural" etc.
SPLIT_COLUMN = "mammal"

# ------------------------------------------------------------------ inspect CSV columns
print("Available binary columns in CSV:")
binary_cols = [c for c in meta.columns if meta[c].nunique() == 2]
print(f"  {binary_cols}")
print(f"\nCurrently splitting by: '{SPLIT_COLUMN}'")
group0 = meta[meta[SPLIT_COLUMN] == 0]["category"].unique()
group1 = meta[meta[SPLIT_COLUMN] == 1]["category"].unique()
print(f"  {SPLIT_COLUMN}=0: {len(group0)} categories  e.g. {group0[:5]}")
print(f"  {SPLIT_COLUMN}=1: {len(group1)} categories  e.g. {group1[:5]}")

# ------------------------------------------------------------------ load
ROI_IDS    = {"V1": 1, "V4": 2, "IT": 3}
ROI_COLORS = {"V1": "blue", "V4": "coral", "IT": "red"}
roi_data   = {}

for roi_name, roi_id in ROI_IDS.items():
    print(f"\nLoading {roi_name}...")
    roi_data[roi_name] = load_data(
        roi=roi_id,
        sessions=SESSIONS,
        signals=(SIGNAL,),
        time_range=(-100, 400),
    )

time     = roi_data["V1"]["time"]
id_to_split = meta.set_index("im_id")[SPLIT_COLUMN]

# ------------------------------------------------------------------ plot 1
# one figure: all 3 ROIs overlaid, group 0 vs group 1
GROUP_COLORS = {0: "royalblue", 1: "tomato"}
GROUP_LABELS = {0: f"{SPLIT_COLUMN}=0", 1: f"{SPLIT_COLUMN}=1"}

fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True)

for ax, (roi_name, roi_id) in zip(axes, ROI_IDS.items()):
    d          = roi_data[roi_name]
    signal     = d[SIGNAL]           # [channels, trials, time]
    im_numbers = d["im_number"]      # [trials]

    # get split label per trial
    trial_split = id_to_split.loc[im_numbers].values

    # average over channels → [trials, time]
    per_trial = signal.mean(axis=0)

    for group_val, col in GROUP_COLORS.items():
        mask       = trial_split == group_val
        group_mean = per_trial[mask].mean(axis=0)
        group_sem  = per_trial[mask].std(axis=0) / np.sqrt(mask.sum())

        ax.plot(time, group_mean, color=col, lw=2,
                label=f"{GROUP_LABELS[group_val]} (n={mask.sum()})")
        ax.fill_between(time,
                        group_mean - group_sem,
                        group_mean + group_sem,
                        alpha=0.15, color=col)

    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.axhline(0, color="gray", lw=0.5, ls=":")
    ax.set_title(roi_name, fontsize=14, fontweight="bold")
    ax.set_xlabel("time (ms)", fontsize=11)
    ax.set_xlim(-100, 400)

axes[0].set_ylabel(f"mean {SIGNAL.upper()} (z-scored)", fontsize=11)
axes[0].legend(fontsize=9)

fig.suptitle(
    f"LFP split by '{SPLIT_COLUMN}' — V1 vs V4 vs IT\n"
    f"(sessions {SESSIONS.tolist()}, mean ± SEM)",
    fontsize=12
)
plt.tight_layout()
savepath = f"{SAVEDIR}/split_{SPLIT_COLUMN}.svg"
plt.savefig(savepath, bbox_inches="tight")
print(f"\nsaved to {savepath}")
plt.show()

# ------------------------------------------------------------------ plot 2
# difference trace: group1 - group0 per ROI
fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharex=True, sharey=True)

for ax, (roi_name, col) in zip(axes, ROI_COLORS.items()):
    d          = roi_data[roi_name]
    signal     = d[SIGNAL]
    im_numbers = d["im_number"]
    trial_split = id_to_split.loc[im_numbers].values
    per_trial   = signal.mean(axis=0)

    mean0 = per_trial[trial_split == 0].mean(axis=0)
    mean1 = per_trial[trial_split == 1].mean(axis=0)
    diff  = mean1 - mean0

    ax.plot(time, diff, color=col, lw=2)
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.axhline(0, color="gray", lw=1, ls=":")
    ax.fill_between(time, diff, 0,
                    where=(diff > 0), alpha=0.2, color="tomato",
                    label=f"{SPLIT_COLUMN}=1 stronger")
    ax.fill_between(time, diff, 0,
                    where=(diff < 0), alpha=0.2, color="royalblue",
                    label=f"{SPLIT_COLUMN}=0 stronger")
    ax.set_title(roi_name, fontsize=14, fontweight="bold")
    ax.set_xlabel("time (ms)", fontsize=11)
    ax.set_xlim(-100, 400)
    ax.legend(fontsize=8)

axes[0].set_ylabel(f"difference\n({SPLIT_COLUMN}=1) − ({SPLIT_COLUMN}=0)", fontsize=10)
fig.suptitle(
    f"Difference trace: '{SPLIT_COLUMN}=1' minus '{SPLIT_COLUMN}=0' — V1 vs V4 vs IT",
    fontsize=12
)
plt.tight_layout()
savepath2 = f"{SAVEDIR}/diff_{SPLIT_COLUMN}.svg"
plt.savefig(savepath2, bbox_inches="tight")
print(f"saved to {savepath2}")
plt.show()