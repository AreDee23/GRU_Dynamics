from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from macaquethings.data_util import load_data
from macaquethings.data_util import load_data
from ephyslib.preprocessing import zscore_per_sess


@dataclass
class NeuralData:
    """Container for neural data returned by macaquethings.load_data."""

    time: np.ndarray          # (T,)
    X: np.ndarray             # (n_trials, n_channels, T)
    y: np.ndarray             # (n_trials,)
    groups: np.ndarray        # (n_trials,)
    im_number: np.ndarray     # (n_trials,)  1-based stimulus IDs
    sess_idx: np.ndarray      # (n_trials,)
    info: Any
    roi_str: str
    arr_str: str
    sess_str: str
    raw_handle: Any           # h5py.File or similar


def load_neural_data(data_cfg: Dict[str, Any]) -> NeuralData:
    """Load neural data using macaquethings.data_util.load_data and wrap it.

    Parameters
    ----------
    data_cfg:
        Configuration dict exactly as expected by `load_data.load_data`.

    Returns
    -------
    NeuralData
        Structured neural data container.
    """
    (
        time,
        X,
        y,
        groups,
        im_number,
        sess_idx,
        info,
        (roi_str, arr_str, sess_str),
        data,
    ) = load_data.load_data(data_cfg)

    return NeuralData(
        time=time,
        X=X,
        y=y,
        groups=groups,
        im_number=im_number,
        sess_idx=sess_idx,
        info=info,
        roi_str=roi_str,
        arr_str=arr_str,
        sess_str=sess_str,
        raw_handle=data,
    )


def select_time_window(
    neural: NeuralData,
    t_min: int,
    t_max: int,
    average: bool = True,
    zscore: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select and preprocess a time window from the neural data.

    The function:
    - selects all time bins with t_min <= time <= t_max
    - optionally averages across the selected time bins
    - optionally z-scores per session

    Parameters
    ----------
    neural:
        NeuralData object.
    t_min:
        Lower bound of time window (inclusive), in milliseconds.
    t_max:
        Upper bound of time window (inclusive), in milliseconds.
    average:
        If True, average across the selected time dimension, resulting in
        shape (n_trials, n_channels). If False, returns
        (n_trials, n_channels, T_sel).
    zscore:
        If True, z-score responses per session using `zscore_per_sess`.
        Only applied when `average=True` (2D data).

    Returns
    -------
    X_sel:
        Preprocessed neural responses. Shape (n_trials, n_channels)
        if `average=True`, otherwise (n_trials, n_channels, T_sel).
    t_mask:
        Boolean mask over `neural.time` indicating selected time bins.
    """
    time = neural.time
    t_mask = (time >= t_min) & (time <= t_max)

    if not t_mask.any():
        raise ValueError(
            f"No time points selected for window [{t_min}, {t_max}]. "
            f"Available range: {time.min()}–{time.max()} ms."
        )

    X_sel = neural.X[..., t_mask]  # (n_trials, n_channels, T_sel)

    if average:
        X_sel = X_sel.mean(axis=-1)  # (n_trials, n_channels)
        if zscore:
            X_sel = zscore_per_sess(X_sel, neural.sess_idx)
    # else: keep full time window, no z-scoring here (3D data)

    return X_sel, t_mask
