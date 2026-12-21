"""
mds_projection.py
-----------------
MDS on a time series of RDMs.

- Input 1 - r is a squared Euclidean distance between z-scored patterns, so MDS
  is run on sqrt(2 (1 - r)) (the actual Euclidean distance).
- RDMs are smoothed over time (display only) to suppress frame-to-frame noise.
- Frame 0 starts from a consensus layout (classical MDS of the mean RDM); every
  later frame is warm-started from the previous frame, so layouts stay continuous.
- Stress is Kruskal stress-1 (scale-free), computed on the MDS input distances.
- Display size is either per frame (shape only) or one shared scale (real size).
"""

import numpy as np
from sklearn.manifold import MDS
from scipy.linalg import orthogonal_procrustes
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import pdist


def check_rdm(rdm, atol=1e-6):
    if not np.isfinite(rdm).all():
        raise ValueError("RDM contains NaN/inf")
    if not np.allclose(rdm, rdm.T, atol=atol):
        raise ValueError("RDM is not symmetric")
    if not np.allclose(np.diag(rdm), 0, atol=atol):
        raise ValueError("RDM diagonal is not zero")


def to_distance(rdm):
    """1 - r (squared Euclidean on z-scored patterns) -> Euclidean distance."""
    d = np.sqrt(np.clip(2.0 * rdm, 0.0, None))
    np.fill_diagonal(d, 0.0)
    return d


def smooth_rdms(rdms, sigma):
    if sigma and sigma > 0:
        return gaussian_filter1d(rdms, sigma=sigma, axis=0, mode="nearest")
    return rdms


def stress1(D, xy):
    iu = np.triu_indices_from(D, k=1)
    d, dh = D[iu], pdist(xy)
    return float(np.sqrt(((d - dh) ** 2).sum() / (d ** 2).sum()))


def mds_frame(D, init=None, n_components=2, random_state=42):
    """Metric MDS on a distance matrix. init=None -> classical MDS start."""
    mds = MDS(n_components=n_components, metric="precomputed", metric_mds=True,
              n_init=1, init="classical_mds", max_iter=1000, eps=1e-6,
              random_state=random_state)
    xy = mds.fit_transform(D) if init is None else mds.fit_transform(D, init=init)
    return xy


def align_frames(coords, n_iter=10, tol=1e-6):
    """Rotate/reflect every frame onto a consensus. No scaling."""
    n_times = coords.shape[0]
    centered = coords - coords.mean(axis=1, keepdims=True)
    ref = centered[0].copy()
    aligned = centered.copy()
    for _ in range(n_iter):
        for t in range(n_times):
            R, _ = orthogonal_procrustes(centered[t], ref)
            aligned[t] = centered[t] @ R
        new_ref = aligned.mean(axis=0)
        change = np.linalg.norm(new_ref - ref)
        ref = new_ref
        if change <= tol * max(np.linalg.norm(ref), 1e-12):
            break
    return aligned


def compute_mds_timeseries(rdms, n_components=2, smooth_sigma=2.0):
    """
    rdms: [n_times, n_cats, n_cats] correlation distances (1 - r).
    Returns aligned coords [n_times, n_cats, 2] (real size) and stress-1 [n_times].
    """
    n_times, n_cats, _ = rdms.shape
    D = np.array([to_distance(r) for r in smooth_rdms(rdms, smooth_sigma)])
    for t in range(n_times):
        check_rdm(D[t])

    prev = mds_frame(D.mean(axis=0), n_components=n_components)  # consensus start
    coords = np.zeros((n_times, n_cats, n_components))
    stress = np.zeros(n_times)
    for t in range(n_times):
        coords[t] = mds_frame(D[t], init=prev, n_components=n_components)
        stress[t] = stress1(D[t], coords[t])
        prev = coords[t]

    aligned = align_frames(coords)
    print(f"MDS done: {n_times} frames | stress-1 min/median/max = "
          f"{stress.min():.2f} / {np.median(stress):.2f} / {stress.max():.2f}")
    return aligned, stress


def display_scale(coords_list, q=99):
    radii = []
    for c in coords_list:
        centered = c - c.mean(axis=1, keepdims=True)
        radii.append(np.sqrt((centered ** 2).sum(axis=2)).ravel())
    return float(np.percentile(np.concatenate(radii), q))


def rescale_for_display(coords, scale=None, per_frame=False):
    """per_frame=True: every frame gets RMS radius 1 (static size, shape only).
    Otherwise divide by one shared scale (real size changes stay visible)."""
    centered = coords - coords.mean(axis=1, keepdims=True)
    if per_frame:
        rms = np.sqrt((centered ** 2).sum(axis=2).mean(axis=1))
        return centered / np.maximum(rms, 1e-12)[:, None, None]
    if scale is None:
        scale = display_scale([coords])
    return centered / scale