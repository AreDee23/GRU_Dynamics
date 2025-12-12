from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .models import EncodingResults


def summarize_results(results: EncodingResults) -> tuple[float, float]:
    """Return simple aggregate summaries of encoding performance.

    Returns
    -------
    mean_corr:
        Mean channel-wise correlation across all channels.
    mean_r2:
        Mean channel-wise R² across all channels.
    """
    mean_corr = np.nanmean(results.scores_corr)
    mean_r2 = np.nanmean(results.scores_r2)
    return mean_corr, mean_r2


def plot_channel_histograms(
    results: EncodingResults,
    savedir: str | None = None,
    prefix: str = "",
) -> None:
    """Plot histograms of channel-wise correlation and R² scores."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].hist(results.scores_corr[~np.isnan(results.scores_corr)], bins=30)
    axes[0].set_title("Channel-wise correlation")
    axes[0].set_xlabel("r")
    axes[0].set_ylabel("# channels")

    axes[1].hist(results.scores_r2[~np.isnan(results.scores_r2)], bins=30)
    axes[1].set_title("Channel-wise R²")
    axes[1].set_xlabel("R²")
    axes[1].set_ylabel("# channels")

    fig.tight_layout()

    if savedir is not None:
        import os

        os.makedirs(savedir, exist_ok=True)
        fname = f"{prefix}_encoding_histograms.png" if prefix else "encoding_histograms.png"
        fig.savefig(os.path.join(savedir, fname), dpi=200)

    plt.close(fig)



def plot_layer_performance(
    layer_names: list[str],
    results_per_layer: list[EncodingResults],
    savedir: str | None = None,
    metric: str = "corr",
    prefix: str = "",
) -> None:
    """Plot mean encoding performance per layer.

    Parameters
    ----------
    layer_names:
        Names of layers, in the same order as `results_per_layer`.
    results_per_layer:
        List of EncodingResults, one per layer.
    savedir:
        If not None, save the figure to this directory.
    metric:
        'corr' for mean correlation, 'r2' for mean R².
    prefix:
        Optional filename prefix when saving.
    """
    if metric == "corr":
        values = [np.nanmean(res.scores_corr) for res in results_per_layer]
        ylabel = "Mean channel correlation"
    elif metric == "r2":
        values = [np.nanmean(res.scores_r2) for res in results_per_layer]
        ylabel = "Mean channel R²"
    else:
        raise ValueError(f"Unknown metric '{metric}'. Use 'corr' or 'r2'.")

    x = np.arange(len(layer_names))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, values, marker="o")
    ax.set_xticks(x)
    ax.set_xticklabels(layer_names, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Layer")
    ax.set_title("Encoding performance per layer")
    fig.tight_layout()

    if savedir is not None:
        import os

        os.makedirs(savedir, exist_ok=True)
        metric_str = "corr" if metric == "corr" else "r2"
        fname = f"{prefix}_layer_performance_{metric_str}.png" if prefix else f"layer_performance_{metric_str}.png"
        fig.savefig(os.path.join(savedir, fname), dpi=200)

    plt.close(fig)
    
    
def plot_pca_cumulative_variance(
    E: np.ndarray,
    savedir: str | None = None,
    prefix: str = "",
    max_components: int | None = None,
    target_var: float = 0.95,
) -> None:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    import os

    E = E.astype(np.float32, copy=False)

    scaler = StandardScaler(with_mean=True, with_std=True)
    E_scaled = scaler.fit_transform(E)

    n_max = int(min(E_scaled.shape[0], E_scaled.shape[1]))
    n_comp = None if max_components is None else int(min(max_components, n_max))

    pca = PCA(n_components=n_comp, svd_solver="full")
    pca.fit(E_scaled)

    cumvar = np.cumsum(pca.explained_variance_ratio_)
    k_target = int(np.searchsorted(cumvar, target_var) + 1)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.arange(1, len(cumvar) + 1), cumvar)
    ax.axhline(target_var, linestyle="--")
    ax.axvline(k_target, linestyle="--")
    ax.set_xlabel("# components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("PCA cumulative explained variance")
    ax.set_ylim(0, 1.01)
    ax.text(0.02, 0.05, f"k@{int(target_var*100)}% = {k_target}", transform=ax.transAxes)
    fig.tight_layout()

    if savedir is not None:
        os.makedirs(savedir, exist_ok=True)
        fname = f"{prefix}_pca_knee.png" if prefix else "pca_knee.png"
        fig.savefig(os.path.join(savedir, fname), dpi=200)

    plt.close(fig)
