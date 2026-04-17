import numpy as np
from sklearn.preprocessing import StandardScaler

def mean_center_per_sess(X, s, copy=True):
    """
    mean center the data in each bin and session separately

    ARGS:
        X    -   ndarray where the first axis is trials
        s    -   vector of same ln as X. contains session indices
        copy -   copy X to avoid overwriting data

    RETURNS
        a normalized version of X (potentially the same object or a new copy)
    """
    assert len(X) == len(s),  'X and s need to have the same first axis'
    if copy:
        X = X.copy()
    for sess in np.unique(s):
        idx = s == sess
        X[idx] -= X[idx].mean(axis=0)
    return X

def zscore_per_sess(X, s, copy=True):
    assert len(X) == len(s),  'X and s need to have the same first axis'
    if copy:
        X = X.copy()
    for sess in np.unique(s):
        idx = s == sess
        X[idx] -= X[idx].mean(axis=0)
        X[idx] /= X[idx].std(axis=0)
    return X


def global_scaling(X, copy=True):
    """
    globally scales each time bin in a time courses without altering geometry.
    This function computes the standard deviation jointly for all channels and trials
    for a given time point and normalizes all channels together
    (by dividing by the std of the flattened first two axes)

    This can help convergence for models that expect data to have unit variance
    without normalizing channels separately (This is a nonlinear operation and can
    obscure linear subspaces).

    Note that this causes each time bin to have the same 'global' variance of 1.
    If the norm of the signal changes over the time course this aspect of the data is removed.

    ARGS:
        X       - the data to normalize. Must have two or more axes: trials x channels [x ...]
        copy    - whether to create a copy of X to avoid overwriting data

    RETURNS:
        a scaled version of X (potentially a copy)

    """
    assert len(X.shape) >= 2, 'X needs at least a trial and a channel dimension'
    if copy:
        X = X.copy()
    Xstd = X.std(axis=(0, 1), keepdims=True)
    X /= Xstd
    return X
