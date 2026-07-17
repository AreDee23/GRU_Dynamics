"""
mds_projection.py
------------------
Projects a time series of RDMs into 2D using MDS, with Procrustes alignment
across consecutive timepoints so the resulting movie is smooth (no random
flips/rotations between frames that would otherwise occur because MDS
solutions are only unique up to rotation/reflection/translation).
"""

import numpy as np
from sklearn.manifold import MDS
from scipy.spatial import procrustes


def compute_mds_timeseries(rdms, n_components=2, random_state=42, n_init=4):
    # Function signature still has n_init=4 (for backwards compatibility)

    n_times, n_cats, _ = rdms.shape
    coords = np.zeros((n_times, n_cats, n_components))
    stress = np.zeros(n_times)

    for t in range(n_times):
        mds = MDS(
            n_components=n_components,
            metric="precomputed",
            random_state=random_state,
            n_init=1,  # ← Use 1 here because init='classical_mds' only does 1 iteration
            normalized_stress=False,
            init="classical_mds",
        )
        coords[t] = mds.fit_transform(rdms[t])
        stress[t] = mds.stress_

        if t % 10 == 0:
            print(f"  MDS timepoint {t + 1}/{n_times}  stress={stress[t]:.2f}")

    aligned = np.zeros_like(coords)
    aligned[0] = coords[0]
    for t in range(1, n_times):
        ref_standardized, moving_standardized, disparity = procrustes(
            aligned[t - 1], coords[t]
        )
        aligned[t] = moving_standardized

    print(f"MDS + Procrustes alignment complete: {n_times} frames")
    return aligned, stress


def rescale_for_display(coords, target_radius=1.0):
    """Rescale all frames together (not per-frame) so relative size changes
    across time remain visible.


    """
    centered = coords - coords.mean(axis=1, keepdims=True)
    global_max = np.abs(centered).max()
    if global_max == 0:
        return centered
    return centered / global_max * target_radius
