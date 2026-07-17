import numpy as np
import matplotlib.pyplot as plt
from load_data import load_data

SAVEDIR  = "/share/klab/danthes/rdaubert/GRU/scripts/Visualizations/Vis_results"
SESSIONS = np.array([0, 2, 3, 4, 5])   # skip session 1 (incomplete)
SIGNAL   = "lfp"                         # swap to "mua" if needed

ROI_COLORS = {"V1": "steelblue", "V4": "coral", "IT": "seagreen"}
ROI_IDS    = {"V1": 1, "V4": 2, "IT": 3}

# ------------------------------------------------------------------ load
roi_data = {}
for roi_name, roi_id in ROI_IDS.items():
    print(f"Loading {roi_name}...")
    roi_data[roi_name] = load_data(
        roi=roi_id,
        sessions=SESSIONS,
        signals=(SIGNAL,),
        time_range=(-100, 400),
    )

time = roi_data["V1"]["time"]

# ------------------------------------------------------------------ plot 1
# grand mean per ROI — all categories collapsed, all on one axis
fig, ax = plt.subplots(figsize=(10, 4))

for roi_name, col in ROI_COLORS.items():
    signal = roi_data[roi_name][SIGNAL]       # [channels, trials, time]

    # average over channels → [trials, time], then over trials → [time]
    per_trial  = signal.mean(axis=0)
    grand_mean = per_trial.mean(axis=0)
    grand_sem  = per_trial.std(axis=0) / np.sqrt(per_trial.shape[0])

    ax.plot(time, grand_mean, color=col, lw=2, label=roi_name)
    ax.fill_between(time,
                    grand_mean - grand_sem,
                    grand_mean + grand_sem,
                    alpha=0.15, color=col)

ax.axvline(0, color="k", lw=0.8, ls="--", label="stimulus onset")
ax.axhline(0, color="gray", lw=0.5, ls=":")
ax.set_xlabel("time (ms)", fontsize=11)
ax.set_ylabel(f"mean {SIGNAL.upper()} (z-scored)", fontsize=11)
ax.set_xlim(-100, 400)
ax.legend(fontsize=10)
ax.set_title("Grand mean LFP per ROI — all categories, all trials\n"
             f"(sessions {SESSIONS.tolist()})", fontsize=12)
plt.tight_layout()
savepath = f"{SAVEDIR}/grand_mean_roi.svg"
plt.savefig(savepath, bbox_inches="tight")
print(f"saved to {savepath}")
plt.show()

# ------------------------------------------------------------------ plot 2
# one subplot per ROI — shows response shape more clearly
# also auto-detects response onset
fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

for ax, (roi_name, col) in zip(axes, ROI_COLORS.items()):
    signal = roi_data[roi_name][SIGNAL]

    per_trial  = signal.mean(axis=0)
    grand_mean = per_trial.mean(axis=0)
    grand_sem  = per_trial.std(axis=0) / np.sqrt(per_trial.shape[0])

    ax.plot(time, grand_mean, color=col, lw=2)
    ax.fill_between(time,
                    grand_mean - grand_sem,
                    grand_mean + grand_sem,
                    alpha=0.2, color=col)
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.axhline(0, color="gray", lw=0.5, ls=":")
    ax.set_ylabel(f"{roi_name}\n(z-scored)", fontsize=11)
    ax.set_xlim(-100, 400)

    # annotate response onset — first timepoint exceeding 2 SEM above baseline
    baseline_mask = time < 0
    baseline_std  = per_trial[:, baseline_mask].mean(axis=0).std()
    threshold     = 2 * baseline_std
    above         = np.where((time > 0) & (grand_mean > threshold))[0]
    if len(above) > 0:
        onset_ms = time[above[0]]
        ax.axvline(onset_ms, color=col, lw=1.2, ls=":",
                   label=f"onset ~{onset_ms:.0f} ms")
        ax.legend(fontsize=9, loc="upper right")

axes[-1].set_xlabel("time (ms)", fontsize=11)
fig.suptitle("Grand mean LFP per ROI — staggered onset V1 → V4 → IT\n"
             f"(sessions {SESSIONS.tolist()})", fontsize=12)
plt.tight_layout()
savepath2 = f"{SAVEDIR}/grand_mean_roi_subplots.svg"
plt.savefig(savepath2, bbox_inches="tight")
print(f"saved to {savepath2}")
plt.show()