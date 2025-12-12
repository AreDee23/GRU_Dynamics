from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


@dataclass
class EncodingResults:
    """Results of an encoding model fit."""

    scores_corr: np.ndarray          # (n_channels,) mean test correlation across folds
    scores_r2: np.ndarray            # (n_channels,) mean test R² across folds
    fold_scores_corr: np.ndarray     # (n_folds, n_channels)
    fold_scores_r2: np.ndarray       # (n_folds, n_channels)
    n_components_per_fold: List[int] # PCA components used per fold
    explained_var_per_fold: List[float] # Explained variance by PCA per fold
    alpha: float                     # ridge regularization strength
    config: Dict[str, Any]           # metadata (monkey, roi, layer, etc.)


def _compute_channel_correlations(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """Compute Pearson correlation per channel.

    Parameters
    ----------
    y_true:
        Ground truth, shape (n_samples, n_channels).
    y_pred:
        Predictions, shape (n_samples, n_channels).

    Returns
    -------
    corr:
        Correlation per channel, shape (n_channels,).
    """
    n_samples, n_channels = y_true.shape
    corr = np.empty(n_channels, dtype=float)

    for ch in range(n_channels):
        t = y_true[:, ch]
        p = y_pred[:, ch]

        if np.allclose(t, t[0]) or np.allclose(p, p[0]):
            corr[ch] = np.nan
            continue

        r, _ = pearsonr(t, p)
        corr[ch] = r

    return corr


def run_ridge_encoding(
    E: np.ndarray,
    N: np.ndarray,
    im_number: np.ndarray,
    n_splits: int = 5,
    alpha: float = 1.0,
    pca_var: float = 0.95,
    config: Dict[str, Any] | None = None,
) -> EncodingResults:
    """Run a ridge encoding model with PCA (95% variance) and stimulus-group CV.

    Parameters
    ----------
    E:
        Trial-wise embeddings, shape (n_trials, d_embed).
    N:
        Trial-wise neural responses, shape (n_trials, n_channels).
        Typically output of `select_time_window(..., average=True)`.
    im_number:
        Stimulus ID per trial (1-based). Used as grouping variable so that
        all repetitions of a stimulus are kept in the same fold.
    n_splits:
        Number of cross-validation folds.
    alpha:
        Ridge regularization strength.
    pca_var:
        Fraction of explained variance to keep in PCA (e.g. 0.95).
    config:
        Optional metadata dict (monkey, roi, layer, time window, etc.).

    Returns
    -------
    EncodingResults
        Aggregated encoding performance across folds.
    """
    if E.shape[0] != N.shape[0]:
        raise ValueError(
            f"E and N must have the same number of trials. "
            f"Got E: {E.shape[0]}, N: {N.shape[0]}."
        )
    if E.shape[0] != im_number.shape[0]:
        raise ValueError(
            f"E and im_number must have the same number of trials. "
            f"Got E: {E.shape[0]}, im_number: {im_number.shape[0]}."
        )

    n_trials, n_channels = N.shape
    if config is None:
        config = {}

    group_kfold = GroupKFold(n_splits=n_splits)
    groups = im_number  # ensures all repetitions of a stimulus stay together

    fold_corr = []
    fold_r2 = []
    n_components_per_fold: List[int] = []
    explained_var_per_fold: List[float] = []

    for fold_idx, (train_idx, test_idx) in enumerate(
        group_kfold.split(E, N, groups=groups)
    ):
        E_train, E_test = E[train_idx], E[test_idx]
        N_train, N_test = N[train_idx], N[test_idx]

        # Standardize embeddings
        scaler = StandardScaler(with_mean=True, with_std=True)
        E_train_scaled = scaler.fit_transform(E_train)
        E_test_scaled = scaler.transform(E_test)

        # PCA to specified explained variance
        pca = PCA(n_components=pca_var, svd_solver="full")
        E_train_pca = pca.fit_transform(E_train_scaled)
        E_test_pca = pca.transform(E_test_scaled)
        n_components_per_fold.append(pca.n_components_)
        explained_var_per_fold.append(float(pca.explained_variance_ratio_.sum()))

        # Multi-output ridge regression: one model, all channels
        ridge = Ridge(alpha=alpha, fit_intercept=True)
        ridge.fit(E_train_pca, N_train)

        N_pred = ridge.predict(E_test_pca)

        # Metrics
        corr = _compute_channel_correlations(N_test, N_pred)
        r2 = r2_score(N_test, N_pred, multioutput="raw_values")

        fold_corr.append(corr)
        fold_r2.append(r2)

    fold_scores_corr = np.stack(fold_corr, axis=0)  # (n_folds, n_channels)
    fold_scores_r2 = np.stack(fold_r2, axis=0)      # (n_folds, n_channels)

    scores_corr = np.nanmean(fold_scores_corr, axis=0)
    scores_r2 = np.nanmean(fold_scores_r2, axis=0)

    return EncodingResults(
        scores_corr=scores_corr,
        scores_r2=scores_r2,
        fold_scores_corr=fold_scores_corr,
        fold_scores_r2=fold_scores_r2,
        n_components_per_fold=n_components_per_fold,
        explained_var_per_fold=explained_var_per_fold,
        alpha=alpha,
        config=config,
    )
