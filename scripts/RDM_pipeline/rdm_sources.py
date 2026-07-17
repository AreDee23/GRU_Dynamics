"""
rdm_sources.py
--------------
Standardized loader interface for RDM time series from different sources.
Every loader returns a dict in the same format so downstream code (MDS,
plotting) never needs to know where the RDM came from.

Standard format:
    {
        "rdms"       : np.ndarray [n_times, n_cats, n_cats]  dissimilarity matrices
        "times"      : np.ndarray [n_times]                  ms, bin centers
        "categories" : np.ndarray [n_cats]                    category names, sorted
                                                                to match RDM row/col order
        "source_name": str                                    label for plots/filenames
    }

To add a new source (e.g. GRU hidden states), write a new loader function
here that returns this exact format, then point the pipeline at it.
"""

import pickle as pkl
import numpy as np


def load_brain_rdm(pkl_path, source_name=None):
    """Load RDMs produced by compute_rdms.py for one ROI.

    Parameters
    ----------
    pkl_path : str
        Path to e.g. results/rdms/IT_rdms.pkl
    source_name : str or None
        Label used in filenames/titles. Defaults to the filename stem.
    """
    with open(pkl_path, "rb") as f:
        data = pkl.load(f)

    if source_name is None:
        import os
        source_name = os.path.splitext(os.path.basename(pkl_path))[0]

    return {
        "rdms"       : data["rdms"],         # [n_times, n_cats, n_cats]
        "times"      : data["times"],        # [n_times]
        "categories" : data["categories"],   # [n_cats]
        "source_name": source_name,
    }


def load_gru_hidden_rdm(pkl_path, source_name=None):
    """Load GRU hidden-state RDMs computed by extract_gru_rdms.py.

    Same format as load_brain_rdm — the output of extract_gru_rdms.py
    already uses the standard dict structure, so this is just a thin wrapper.

    Parameters
    ----------
    pkl_path    : str  path to e.g. results/rdms/GRU_hidden_fold0_rdms.pkl
    source_name : str or None
    """
    with open(pkl_path, "rb") as f:
        data = pkl.load(f)

    if source_name is None:
        import os
        source_name = os.path.splitext(os.path.basename(pkl_path))[0]

    return {
        "rdms": data["rdms"],
        "times": data["times"],
        "categories": data["categories"],
        "source_name": source_name,
    }


def validate_rdm_source(data):
    """Sanity check that a loaded source conforms to the standard format."""
    assert "rdms" in data and data["rdms"].ndim == 3, \
        "rdms must be [n_times, n_cats, n_cats]"
    n_times, n_cats, n_cats2 = data["rdms"].shape
    assert n_cats == n_cats2, "RDMs must be square"
    assert len(data["times"]) == n_times, "times length must match rdms n_times"
    assert len(data["categories"]) == n_cats, "categories length must match rdm size"
    print(f"[{data['source_name']}] OK: {n_times} timepoints, {n_cats} categories, "
          f"time range {data['times'][0]:.0f} to {data['times'][-1]:.0f} ms")
    return True
