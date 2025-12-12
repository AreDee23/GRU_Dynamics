import numpy as np
import os
from os import path
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt

from macaquethings.data_util import load_data
from macaquethings.rdm_util import get_rdm_design_sort_indices
from macaquethings.plotting.rdm import plot_model_rdm
from ephyslib.preprocessing import zscore_per_sess
from ephyslib.rdm import compute_robust_rdm

# output goes here
savedir = path.join('results', 'examples', 'compute_rdms')
os.makedirs(savedir, exist_ok=True)

# ------------------------------------------------------------------------------------------------------
# DATA LOADING
# ------------------------------------------------------------------------------------------------------

# NOTE: If channel selection fails due to missing dprime results, run dprime computation first (./submit/dprime.sh)

data_cfg = dict(
    monkey="monkeyF",  # which monkey to load. Can be monkeyF or monkeyN
    labels="category", # labels to use. Can be any column in stimulus_information.csv. Most commonly 'filenames' or 'category'
    baseline=0,        # whether to apply baseline correction. Usually not necessary
    session_ids=np.array([0, 1, 2, 3, 4, 5]),  # which sessions to include. For monkeyF available sessions are [0, 1, 2, 3, 4, 5]. For monkeyN [0, 3, 4]
    array_indices=np.arange(16) + 1,           # which arrays to use. Both monkeys have 16 arrays, 6 is reported broken for monkeyN
    rois=np.array([3]),                        # which rois to load. Can be 1 (V1), 2 (V4) and 3 (IT), or any combination
    good_channel_threshold=1.5,                # filter channels based on dprime. Negative numbers imply no filtering. 
    session_ids_for_channel_selection=np.array([0, 1, 2, 3, 4, 5]),  # sessions to use for dprime. Usually same as session_ids
    neural_data="lfp",                         # lfp or mua, usually lfp.
    dataset="allMUA",                          # allows loading of other datasets such as the original THINGS 22k dataset.
)

time, X, y, groups, im_number, sess_idx, info, (roi_str, arr_str, sess_str), data = load_data.load_data(data_cfg)


print("*** loaded data ***")
print(f"Neural data: {X.shape} - [trials x channels x time]")
print(f"Time (in milliseconds from stimulus onset): {time.shape}, {time.min()}ms - {time.max()}ms")
print(f"There are {len(np.unique(y))} unique labels for label column {data_cfg['labels']}.")

unique_sessions, count_per_session = np.unique(sess_idx, return_counts=True)
print(f"Loaded data from {len(unique_sessions)} sessions:")
for s, c in zip(unique_sessions, count_per_session):
    print(f"sess {s}: {c} trials.")

# --- for each channel, we can find out which array it belongs to:
# 'data' holds a handle to the h5 file. This allows for access to all information in the dataset:
selected_channels = info['channel_mask'][:]  # 1024 booleans, True if this channel was loaded
array_ids = data['array_ids'][:]             # 1024 ids, array each channel belongs to
array_ids = array_ids[selected_channels]     # select only entries for loaded channels

assert len(array_ids) == X.shape[1]          # if all went to plan this should match

# ------------------------------------------------------------------------------------------------------
# PREPROCESS DATA
# ------------------------------------------------------------------------------------------------------

# select an interesting interval for computing an IT RDM
# categorical information is available around 120ms

t_select = np.arange(110, 130)  # choose a bin
t_mask = np.isin(time, t_select)

X_select = X[..., t_mask]
print(X_select.shape)

# average over selected window
X_select = X_select.mean(axis=-1)

# z-score the data
# since sessions may have different signal amplitudes and means we z-score separately in each session
# ephyslib has a utility function for this
X_select = zscore_per_sess(X_select, sess_idx)

# ------------------------------------------------------------------------------------------------------
# COMPUTE AND PLOT RDMs
# ------------------------------------------------------------------------------------------------------

# compute RDM over the selected label
# the function repeatedly computes RDMs from subsets of the data and averages
# this ensures the same number of samples for each category for each RDM computation
metric = 'correlation'
n_samples = 1_000  # number of RDMs to compute
n_avg = 10         # number of trials per category in each sample

# stimuli to include for the RDM, the returned RDM will have the same sorting as this vector
unique_labels = np.sort(np.unique(y))  
rdm = compute_robust_rdm(X_select, y, unique_labels, n_avg, n_samples, metric, parallel=True, progress=True)

# for plotting the RDM, we want a sensible sorting (not alphabetical)
# this function selects the column in the stimulus_information.csv that was used for labeling the data during loading (see datasets folder), and returns a sensible sorting according to our experimental design
sort_idx = get_rdm_design_sort_indices(reduce_to_column=data_cfg['labels'])

# finally, plot an RDM
plt.figure()
# sort the RDM, making sure we sort both axes in the same way
plt.imshow(squareform(rdm)[sort_idx][:, sort_idx], cmap='magma', vmin=0, vmax=2)
plt.colorbar()
plt.title(f"{data_cfg['monkey']} - {data_cfg['labels']} - IT - {metric} distance")
plt.savefig(path.join(savedir, f"rdm_{data_cfg['monkey']}_{data_cfg['labels']}_it.png"), dpi=200)

# to help with interpreting the RDM we can also plot the 'design RDM':
plt.figure(figsize=(10,10))
ax = plt.gca()
plot_model_rdm(ax)
plt.savefig(path.join(savedir, 'category_model_rdm.png'), dpi=200)

