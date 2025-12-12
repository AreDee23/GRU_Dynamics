from __future__ import annotations

from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np

from .models import EncodingResults


def summarize_results(results: EncodingResults) -> Tuple[float, float]:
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

    axes[1].hist(results.scores_r2, bins=30)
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
