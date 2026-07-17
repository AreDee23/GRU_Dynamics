import h5py
import numpy as np
import matplotlib.pyplot as plt

trial_idx = 32

with h5py.File("/share/klab/danthes/rdaubert/GRU/datasets/monkeyF/allMUA.h5", "r") as f:
    # 1. Load ONLY the time axis
    time = f["time"][:]

    # 2. Load ONLY the label for this specific trial
    y_label = f["im_number"][trial_idx]

    # 3. Load ONLY the neural data for this specific trial to save 74GB of RAM!
    # Shape in file is [channels, trials, time]
    # So we slice: [all channels, this specific trial, all timepoints]
    X_trial = f["lfp"][:, trial_idx, :]  # You can change "lfp" to "mua" if you prefer



# X_trial is now shape [1024, 550] (channels x time)
# You have 1024 channels, but a 4x4 plot only holds 16.
# The loop below will naturally just plot the first 16 channels!

fig, axes = plt.subplots(4, 4, figsize=(14, 10), sharex=True, sharey=True)
for ch, ax in enumerate(axes.flat):

    ax.plot(time, X_trial[ch, :], lw=0.8)
    ax.axvline(0, color="k", lw=0.5, ls="--")
    ax.set_title(f"ch {ch + 1}", fontsize=8)
    ax.set_xlabel("time (ms)")

plt.suptitle(f"Trial {trial_idx} — Image Number: {y_label}")
plt.tight_layout()


plt.savefig("/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/default/svg/lfp_single_trial2.svg")
plt.show()