import h5py
import numpy as np
import pandas as pd

H5       = "/share/klab/danthes/rdaubert/GRU/datasets/monkeyF/allMUA.h5"
META_CSV = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"

# ROI mapping based on data exploration
ROI_NAMES = {1: "V1", 2: "V4", 3: "IT"}
# Sessions to use — skip session 1 (incomplete, only 854 images)
GOOD_SESSIONS = np.array([0, 2, 3, 4, 5])


def estimate_memory_gb(n_channels, n_trials, n_time, dtype=np.float64):
    """Estimate memory in GB for a [channels, trials, time] array."""
    return n_channels * n_trials * n_time * np.dtype(dtype).itemsize / 1e9


def load_data(roi=None,
              sessions=GOOD_SESSIONS,
              signals=("lfp",),
              time_range=None,
              h5_path=H5,
              meta_path=META_CSV,
              verbose=True):
    """Load neural data for exploration.

    Parameters
    ----------
    roi       : int, list, or None
                Which ROI(s) to load: 1=V1, 2=V4, 3=IT
                e.g. roi=3 loads IT only
                e.g. roi=[2,3] loads V4 and IT
                None loads all ROIs (very large — not recommended)
    sessions  : array-like
                Which sessions to load. Default skips session 1 (incomplete).
    signals   : tuple of str
                Which signals to load: "lfp", "mua", or both.
    time_range: tuple (start_ms, end_ms) or None
                Subset of time axis to load, e.g. (-50, 400)
                None loads all 550 timepoints.
    h5_path   : str
    meta_path : str
    verbose   : bool

    Returns
    -------
    data : dict with keys:
        lfp / mua      : np.ndarray [channels, trials, time]
        time           : np.ndarray  time axis in ms
        sess_idx       : np.ndarray  session per trial
        im_number      : np.ndarray  image id per trial
        categories     : np.ndarray  category name per trial (from CSV)
        array_ids      : np.ndarray  array id per channel
        rois           : np.ndarray  ROI id per channel
        roi_names      : np.ndarray  ROI name per channel ("V1"/"V4"/"IT")
        meta           : pd.DataFrame  full stimulus metadata
        channel_idx    : np.ndarray  original channel indices
        trial_idx      : np.ndarray  original trial indices
    """
    data = {}

    with h5py.File(h5_path, "r") as f:

        # --- load metadata (small, always safe)
        all_rois      = f["rois"][:]       # [1024]
        all_array_ids = f["array_ids"][:]  # [1024]
        all_sess_idx  = f["sess_idx"][:]   # [16478]
        all_im_number = f["im_number"][:] # [16478]
        all_time      = f["time"][:]       # [550]

        # --- resolve channel indices
        if roi is not None:
            roi_list    = [roi] if np.isscalar(roi) else list(roi)
            channel_idx = np.where(np.isin(all_rois, roi_list))[0]
        else:
            channel_idx = np.arange(len(all_rois))

        # --- resolve trial indices
        trial_idx = np.where(np.isin(all_sess_idx, sessions))[0]

        # --- resolve time indices
        if time_range is not None:
            t_start, t_end = time_range
            time_idx = np.where((all_time >= t_start) & (all_time <= t_end))[0]
        else:
            time_idx = np.arange(len(all_time))

        # --- estimate memory before loading
        n_ch   = len(channel_idx)
        n_tr   = len(trial_idx)
        n_t    = len(time_idx)
        mem_gb = estimate_memory_gb(n_ch, n_tr, n_t) * len(signals)

        if verbose:
            print("=" * 50)
            roi_str = [ROI_NAMES.get(r, str(r)) for r in
                       (roi_list if roi is not None else ROI_NAMES.keys())]
            print(f"Loading: ROI={roi_str}, sessions={sessions.tolist()}")
            print(f"  channels : {n_ch}")
            print(f"  trials   : {n_tr}")
            print(f"  timepoints: {n_t}  "
                  f"({all_time[time_idx[0]]:.0f} to {all_time[time_idx[-1]]:.0f} ms)")
            print(f"  signals  : {signals}")
            print(f"  estimated memory: {mem_gb:.2f} GB")
            print("=" * 50)

        if mem_gb > 8:
            print(f"WARNING: estimated memory {mem_gb:.1f} GB is large.")
            print("Consider loading fewer channels, sessions, or a shorter time range.")

        # --- load neural data
        # h5py requires 1D fancy indexing: slice channels from disk,
        # then filter trials and time in numpy
        for sig in signals:
            arr = f[sig][channel_idx, :]          # [n_ch, 16478, 550]
            arr = arr[:, trial_idx, :]             # [n_ch, n_tr,   550]
            arr = arr[:, :, time_idx]              # [n_ch, n_tr,   n_t]
            data[sig] = arr

    # --- attach metadata
    data["time"]        = all_time[time_idx]
    data["sess_idx"]    = all_sess_idx[trial_idx]
    data["im_number"]   = all_im_number[trial_idx]
    data["array_ids"]   = all_array_ids[channel_idx]
    data["rois"]        = all_rois[channel_idx]
    data["roi_names"]   = np.array([ROI_NAMES.get(r, str(r))
                                    for r in all_rois[channel_idx]])
    data["channel_idx"] = channel_idx
    data["trial_idx"]   = trial_idx

    # --- attach stimulus metadata from CSV
    meta = pd.read_csv(meta_path)
    data["meta"] = meta

    # map im_number -> category for every trial
    id_to_cat = meta.set_index("im_id")["category"]
    data["categories"] = id_to_cat.loc[data["im_number"]].values

    if verbose:
        print(f"Loaded successfully.")
        for sig in signals:
            print(f"  {sig}: {data[sig].shape}  [channels, trials, time]")
        print(f"  unique categories: {len(np.unique(data['categories']))}")
        print(f"  trials per session: "
              + ", ".join([f"sess{s}={( data['sess_idx']==s).sum()}"
                           for s in np.unique(data['sess_idx'])]))

    return data