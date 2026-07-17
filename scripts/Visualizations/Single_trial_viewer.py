import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from load_data import load_data

SAVEDIR  = "/share/klab/danthes/rdaubert/GRU/scripts/Visualizations/Vis_results"
META_CSV = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"
SIGNAL   = "lfp"

# ================================================================== SETTINGS
# Change these to inspect different trials

SESSION   = 0       # which session: 0, 2, 3, 4, 5
IMAGE_ID  = 1       # which image (im_id from stimulus_information.csv, 1-1000)
CHANNEL   = 0       # which channel index within each ROI (0-based)
            #   e.g. 0 = first channel in V1, first in V4, first in IT

# ==================================================================

meta       = pd.read_csv(META_CSV)
id_to_info = meta.set_index("im_id")

# print image info
if IMAGE_ID in id_to_info.index:
    info = id_to_info.loc[IMAGE_ID]
    print(f"Image {IMAGE_ID}: {info['filenames']}  category={info['category']}")
    print(f"  animate={info['animate']}  mammal={info.get('mammal','?')}  "
          f"food={info.get('food','?')}  artificial={info.get('artificial','?')}")
else:
    print(f"WARNING: IMAGE_ID {IMAGE_ID} not found in CSV")

# ------------------------------------------------------------------ load
ROI_IDS    = {"V1": 1, "V4": 2, "IT": 3}
ROI_COLORS = {"V1": "steelblue", "V4": "coral", "IT": "seagreen"}
roi_data   = {}

for roi_name, roi_id in ROI_IDS.items():
    print(f"Loading {roi_name}...")
    roi_data[roi_name] = load_data(
        roi=roi_id,
        sessions=np.array([SESSION]),
        signals=(SIGNAL,),
        time_range=(-100, 400),
    )

time = roi_data["V1"]["time"]

# ------------------------------------------------------------------ find trials for this image
# use IT data to get trial indices (same across ROIs)
im_numbers = roi_data["IT"]["im_number"]
trial_mask = im_numbers == IMAGE_ID
trial_indices = np.where(trial_mask)[0]

print(f"\nSession {SESSION}, image {IMAGE_ID}:")
print(f"  found {len(trial_indices)} trial(s): indices {trial_indices}")

if len(trial_indices) == 0:
    print(f"ERROR: image {IMAGE_ID} not found in session {SESSION}.")
    print(f"  available image ids: {np.unique(im_numbers)[:10]}...")
    exit()

# ------------------------------------------------------------------ plot
# one row per ROI, one line per trial repetition
n_trials = len(trial_indices)
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

for ax, (roi_name, col) in zip(axes, ROI_COLORS.items()):
    d      = roi_data[roi_name]
    signal = d[SIGNAL]   # [channels, trials, time]

    n_channels_in_roi = signal.shape[0]
    if CHANNEL >= n_channels_in_roi:
        print(f"WARNING: CHANNEL={CHANNEL} out of range for {roi_name} "
              f"({n_channels_in_roi} channels). Using channel 0.")
        ch = 0
    else:
        ch = CHANNEL

    # mean across all repetitions of this image
    for i, t_idx in enumerate(trial_indices):
        ax.plot(time, signal[ch, t_idx, :],
                color=col, lw=1.2, alpha=0.7,
                label=f"trial {t_idx}" if i == 0 else None)

    # overlay the mean across repetitions
    mean_trace = signal[ch, trial_indices, :].mean(axis=0)
    ax.plot(time, mean_trace, color="k", lw=2, ls="--", label="mean")

    ax.axvline(0, color="k", lw=0.8, ls=":", alpha=0.5)
    ax.axhline(0, color="gray", lw=0.5, ls=":")
    ax.set_ylabel(f"{roi_name}\n(z-scored)", fontsize=11)
    ax.set_xlim(-100, 400)

    # annotate channel info
    global_ch = d["channel_idx"][ch]
    array_id  = d["array_ids"][ch]
    ax.set_title(f"{roi_name} — channel {ch} (global idx {global_ch}, "
                 f"array {array_id})", fontsize=10, loc="left")
    ax.legend(fontsize=8, loc="upper right")

axes[-1].set_xlabel("time (ms)", fontsize=11)

img_name = id_to_info.loc[IMAGE_ID, "filenames"] if IMAGE_ID in id_to_info.index else f"im_{IMAGE_ID}"
cat_name = id_to_info.loc[IMAGE_ID, "category"] if IMAGE_ID in id_to_info.index else "?"

fig.suptitle(
    f"Single trial LFP — image {IMAGE_ID} ({img_name}, category: {cat_name})\n"
    f"session {SESSION}, channel {CHANNEL} per ROI  "
    f"({n_trials} repetition(s), dashed=mean)",
    fontsize=12
)
plt.tight_layout()
savepath = f"{SAVEDIR}/single_trial_sess{SESSION}_im{IMAGE_ID}_ch{CHANNEL}.svg"
plt.savefig(savepath, bbox_inches="tight")
print(f"\nsaved to {savepath}")
plt.show()

# ------------------------------------------------------------------ summary
print("\n--- Summary ---")
for roi_name in ROI_IDS:
    d = roi_data[roi_name]
    print(f"  {roi_name}: {d[SIGNAL].shape[0]} channels in this ROI")
print(f"\nTo inspect a different trial, change SESSION, IMAGE_ID, or CHANNEL at the top.")
print(f"Valid sessions: [0, 2, 3, 4, 5]")
print(f"Valid image IDs: 1 to 1000")