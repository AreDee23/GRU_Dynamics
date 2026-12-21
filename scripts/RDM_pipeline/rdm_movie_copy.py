"""
rdm_movie.py
------------
One run per call (see SLURM script). For each source in --sources:
  1. Loads the RDMs (brain or GRU, chosen from the FILE NAME)
  2. Computes a stable MDS per frame on Euclidean distances sqrt(2 (1 - r))
     (warm-started, orthogonal-Procrustes-aligned within a source)

Writes into BASE_SAVEDIR/<run-id>/:
  - <run-id>_combined_grid.svg              all ROIs stacked, RDM + MDS at
                                            the key time points (KEY_TIMES_MS)
  - <run-id>_<label>_mds_coords.npz         MDS coordinates, stress, times
  - <run-id>_<label>_combined_movie.gif     RDM + MDS animation for one source
  - <run-id>_V1_V4_IT_multi_roi_movie.gif   V1 / V4 / IT side by side, synced

Display conventions (state these in captions):
  - RDM colour: RANK of the correlation distance (1 - r) among all category
    pairs of the SAME frame, rescaled to [0, 1]. The same colour therefore
    means the same rank across time, areas and brain/GRU. Ranks show order
    only: a rise in overall dissimilarity does not appear as a colour change.
  - RDM axes: categories sorted by semantic group. Coloured strips along the
    left and bottom edges use the SAME colours as the MDS points.
  - MDS: computed on the correlation distances (not on ranks) after light
    smoothing over time (SMOOTH_SIGMA). Frames are warm-started from the
    previous frame and Procrustes-aligned to it, within one source only. Every
    frame is scaled to the same size, so only the shape is shown.
  - Kruskal stress-1 is printed under each MDS panel (optionally faded above
    STRESS_POOR if that is set).
  - Frames outside a panel's time range are shown as "no data" (grey).

Layout: all figures are built from axes placed in INCHES, so group labels,
strips, colour bar and legend can never be cut off or overlap.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
from scipy.stats import rankdata
from scipy.linalg import orthogonal_procrustes

from rdm_sources import load_brain_rdm, load_gru_hidden_rdm, validate_rdm_source
from semantic_groups import get_category_groups, colors_for_groups, GROUP_LABELS, GROUP_COLORS
from scipy.spatial.distance import cdist
from mds_projection import to_distance, smooth_rdms, stress1, mds_frame, check_rdm

# ================================================================== SETTINGS
BASE_SAVEDIR = "/share/klab/danthes/rdaubert/GRU/scripts/Visualizations/Vis_results/rdm_movies"
META_CSV = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"

GIF_FPS = 8
GIF_DPI = 100
TIME_TOL_MS = 10
COLOR_LABEL = "rank of correlation distance\n(0 = most similar, 1 = most dissimilar)"
STRESS_POOR = None         # e.g. 0.2 to fade frames with higher stress-1; None = off
ROI_ORDER = ["V1", "V4", "IT"]
KEY_TIMES_MS = [-50, 0, 50, 80, 110, 150, 200, 300]   # static grid columns
SMOOTH_SIGMA = 2.0         # temporal smoothing of the RDMs before MDS, in frames (0 = off)
PULL = 0.03                # weak pull of each MDS frame towards the previous one, so noisy
                           # frames do not hop around. Keep small: >= 0.3 hides the clusters.

# combined grid settings
GRID_SIZE = 2.2            # side length of each RDM / MDS panel, in inches
GRID_GAP = 0.3             # horizontal gap between panels, in inches

GROUP_HIERARCHY = {
    "human": ["body_parts", "human_face"],
    "animal": ["mammal", "non_mammal"],
    "natural": ["inanimate_natural"],
    "artificial": ["inanimate_manmade"],
}
SUPER_LABELS = {"human": "Human", "animal": "Animal", "natural": "Natural",
                "artificial": "Artificial"}
SORT_GROUP_ORDER = [g for subs in GROUP_HIERARCHY.values() for g in subs] + ["other"]

# short labels for the RDM axis (full GROUP_LABELS are used in the legend)
AXIS_LABELS = {
    "body_parts": "Body parts",
    "human_face": "Human face",
    "mammal": "Mammal",
    "non_mammal": "Non-mammal",
    "inanimate_natural": "Inanimate\nnatural",
    "inanimate_manmade": "Inanimate\nmanmade",
    "other": "Other",
}


def mds_series(rdms, smooth_sigma, pull=PULL, max_iter=300, tol=1e-6):
    """2D metric MDS (SMACOF) for every frame on the distances sqrt(2 (1 - r)).
    Frame 0 starts from its own classical MDS. Every later frame starts from the
    previous layout and is pulled weakly towards it:
        minimise  sum_ij (d_ij - delta_ij)^2 + pull * n * ||X_t - X_(t-1)||^2
    (Guttman update X = (B(X) X + lam * X_prev) / (n + lam)). Frames are first
    put on the same scale (RMS distance 1). Returns coords and stress-1 per frame."""
    D = np.array([to_distance(r) for r in smooth_rdms(rdms, smooth_sigma)])
    for d in D:
        check_rdm(d)
    n_t, n, _ = D.shape
    iu = np.triu_indices(n, k=1)
    D = D / np.maximum(np.sqrt((D[:, iu[0], iu[1]] ** 2).mean(axis=1)), 1e-12)[:, None, None]
    prev = mds_frame(D[0])
    prev = prev - prev.mean(axis=0)
    lam = pull * n
    coords = np.zeros((n_t, n, 2))
    stress = np.zeros(n_t)
    for k in range(n_t):
        X = prev.copy()
        for _ in range(max_iter):
            dist = cdist(X, X)
            np.fill_diagonal(dist, 1.0)
            B = -D[k] / np.maximum(dist, 1e-9)
            np.fill_diagonal(B, 0.0)
            np.fill_diagonal(B, -B.sum(axis=1))
            Xn = (B @ X + lam * prev) / (n + lam)
            Xn -= Xn.mean(axis=0)
            done = np.linalg.norm(Xn - X) < tol * max(np.linalg.norm(Xn), 1e-12)
            X = Xn
            if done:
                break
        coords[k] = X
        stress[k] = stress1(D[k], X)
        prev = X
    print(f"MDS done: {n_t} frames | stress-1 min/median/max = "
          f"{stress.min():.2f} / {np.median(stress):.2f} / {stress.max():.2f}")
    return coords, stress


def align_sequential(coords):
    """Rotate/reflect each frame onto the PREVIOUS aligned frame (no scaling).
    Gives the smallest possible frame-to-frame rotation, so noisy frames do
    not spin. Alignment is within one source only."""
    out = coords - coords.mean(axis=1, keepdims=True)
    for k in range(1, out.shape[0]):
        R, _ = orthogonal_procrustes(out[k], out[k - 1])
        out[k] = out[k] @ R
    return out


def normalize_per_frame(coords):
    """Scale every frame to RMS radius 1 (shape only)."""
    c = coords - coords.mean(axis=1, keepdims=True)
    rms = np.sqrt((c ** 2).sum(axis=2).mean(axis=1))
    return c / np.maximum(rms, 1e-12)[:, None, None]


CMAP = matplotlib.colormaps["viridis"].copy()
CMAP.set_bad("0.92")       # missing frames shown in light grey

meta = pd.read_csv(META_CSV)


# ================================================================== loading
def get_sort_indices(categories, groups):
    sort_key = {g: i for i, g in enumerate(SORT_GROUP_ORDER)}
    idx = sorted(range(len(categories)),
                 key=lambda i: (sort_key.get(groups[i], 99), categories[i]))
    return np.array(idx)


def load_source(pkl_path, label):
    # choose the loader from the FILE NAME, not the directory path
    is_gru = "GRU" in os.path.basename(pkl_path)
    if is_gru:
        data = load_gru_hidden_rdm(pkl_path, source_name=label)
    else:
        data = load_brain_rdm(pkl_path, source_name=label)
    print(f"  loader: {'GRU' if is_gru else 'brain'}  ({os.path.basename(pkl_path)})")
    validate_rdm_source(data)

    categories = np.asarray(data["categories"])
    groups = np.asarray(get_category_groups(meta, categories))
    sort_idx = get_sort_indices(categories, groups)
    return dict(
        name=label,
        rdms=np.asarray(data["rdms"]),
        times=np.asarray(data["times"], dtype=float),
        categories=categories,
        groups=groups,
        sorted_groups=groups[sort_idx],
        colors=colors_for_groups(groups),
        sort_idx=sort_idx,
    )


def rank_transform(all_srcs):
    """Rank-transform each RDM frame on its own: the upper-triangle distances
    (1 - r) of one frame are ranked among all category pairs of that frame
    (ties get the mean rank) and rescaled to [0, 1]. Because every frame uses
    the full 0-1 range, a rise or fall in overall dissimilarity across time
    points, areas or sources does not change the colours; only the ORDER of the
    pairs does. Stored as s['rdms_show']. s['rdms'] (raw 1 - r) is unchanged
    and is used for MDS. The diagonal (distance 0) is shown as rank 0."""
    for s in all_srcs:
        r = s["rdms"]
        n = r.shape[1]
        iu = np.triu_indices(n, k=1)
        out = np.zeros(r.shape, dtype=float)
        for t_i in range(r.shape[0]):
            v = r[t_i][iu]
            rk = (rankdata(v) - 1) / (v.size - 1)           # 0 .. 1
            out[t_i][iu] = rk
            out[t_i][(iu[1], iu[0])] = rk
        s["rdms_show"] = out


def frame_index_map(ref_times, panel_times):
    """Nearest panel frame for each reference time, or -1 if the reference
    time is outside the panel's range (plus half a step)."""
    ref_times = np.asarray(ref_times, dtype=float)
    step = np.max(np.diff(panel_times)) if len(panel_times) > 1 else 0.0
    tol = step / 2
    idx = np.array([np.argmin(np.abs(panel_times - t)) for t in ref_times])
    inside = ((ref_times >= panel_times.min() - tol) &
              (ref_times <= panel_times.max() + tol))
    return np.where(inside, idx, -1)


def frame_data(s, i):
    """Sorted RDM, MDS coords, time label, stress label for frame i.
    Returns NaNs and 'no data' if i < 0."""
    n = len(s["categories"])
    if i < 0:
        return np.full((n, n), np.nan), np.full((n, 2), np.nan), "no data", ""
    rdm = s["rdms_show"][i][np.ix_(s["sort_idx"], s["sort_idx"])]
    st = float(s["stress"][i])
    flag = "  (poor fit)" if (STRESS_POOR is not None and st > STRESS_POOR) else ""
    return (rdm, s["xy"][i],
            f"t = {s['times'][i]:.0f} ms",
            f"stress-1 = {st:.2f}{flag}")


def point_alpha(s, i):
    """Full opacity for reliable frames, faded for poor fits, invisible for no data."""
    if i < 0:
        return 0.0
    if STRESS_POOR is not None and s["stress"][i] > STRESS_POOR:
        return 0.25
    return 0.9


# ================================================================== layout
def build_figure(n_cols, size, gap=0.35, left=2.4, right=0.95,
                 title_h=1.0, mid_h=0.95, stress_h=0.45, legend_h=1.0):
    """Figure with n_cols RDM axes (top) and n_cols MDS axes (below), both
    square with side `size` inches, plus a vertical colour bar at the right of
    the RDM row. Everything is positioned in inches.
    Returns fig, rdm_axes, mds_axes, cax, (W, H)."""
    cbar_gap, cbar_w = 0.35, 0.16
    W = left + n_cols * size + (n_cols - 1) * gap + cbar_gap + cbar_w + right
    H = title_h + size + mid_h + size + stress_h + legend_h
    fig = plt.figure(figsize=(W, H))

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    y_rdm = H - title_h - size
    y_mds = y_rdm - mid_h - size
    rdm_axes, mds_axes = [], []
    for c in range(n_cols):
        x = left + c * (size + gap)
        rdm_axes.append(fig.add_axes(rect(x, y_rdm, size, size)))
        mds_axes.append(fig.add_axes(rect(x, y_mds, size, size)))
    x_cb = left + n_cols * size + (n_cols - 1) * gap + cbar_gap
    cax = fig.add_axes(rect(x_cb, y_rdm, cbar_w, size))
    return fig, rdm_axes, mds_axes, cax, (W, H)


def add_footer(fig, groups, dims, legend_ncol):
    """Legend (full group names) and a one-line caption at the bottom."""
    W, H = dims
    fig.legend(handles=legend_handles(groups), loc="lower center", ncol=legend_ncol,
               frameon=False, fontsize=9, handletextpad=0.3, columnspacing=1.4,
               bbox_to_anchor=(0.5, 0.32 / H))
    fig.text(0.5, 0.10 / H,
             "RDM colour: rank of correlation distance within each frame (order only, same scale in every panel).  "
             "  MDS: each frame scaled to equal size (shape only), aligned within each source.",
             ha="center", va="bottom", fontsize=7.5, color="0.35")


# ================================================================== drawing helpers
def group_spans(sorted_grps):
    spans, start = [], 0
    for i in range(1, len(sorted_grps) + 1):
        if i == len(sorted_grps) or sorted_grps[i] != sorted_grps[start]:
            spans.append((sorted_grps[start], start, i - 1))
            start = i
    return spans


def add_group_labels(ax, sorted_grps, y_labels=True, fs=8.5):
    """White dividers, coloured group strips (left + bottom, same colours as
    the MDS points) and, optionally, text labels on the left. Offsets are in
    inches so they look the same for every panel size."""
    size_in = ax.get_position().width * ax.figure.get_figwidth()
    n = len(sorted_grps)
    gap_in, strip_in = 0.03, 0.09

    def fr(inch):                       # inches -> axes fraction
        return inch / size_in

    spans = group_spans(sorted_grps)
    for _, _, b in spans[:-1]:
        ax.axhline(b + 0.5, color="white", lw=1.0, alpha=0.95)
        ax.axvline(b + 0.5, color="white", lw=1.0, alpha=0.95)

    for grp, a, b in spans:
        col = GROUP_COLORS[grp]
        ax.add_patch(Rectangle((-fr(gap_in + strip_in), a - 0.5), fr(strip_in), b - a + 1,
                               transform=ax.get_yaxis_transform(), facecolor=col,
                               edgecolor="none", clip_on=False))
        ax.add_patch(Rectangle((a - 0.5, -fr(gap_in + strip_in)), b - a + 1, fr(strip_in),
                               transform=ax.get_xaxis_transform(), facecolor=col,
                               edgecolor="none", clip_on=False))

    if not y_labels:
        return

    off_pt = -(gap_in + strip_in) * 72 - 4
    for grp, a, b in spans:
        label = AXIS_LABELS.get(grp, GROUP_LABELS.get(grp, grp))
        n_lines = label.count("\n") + 1
        height_pt = (b - a + 1) / n * size_in * 72
        if height_pt < fs * 1.15 * n_lines:      # would overlap its neighbours
            continue
        ax.annotate(label, xy=(0, (a + b) / 2), xycoords=ax.get_yaxis_transform(),
                    xytext=(off_pt, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=fs, fontweight="bold",
                    linespacing=0.95)

    # bracket + horizontal heading for every super group (human / animal /
    # natural / artificial), in a column left of the group labels
    label_w = 0.085 * fs                       # approx. width (in) of longest group label
    x_line = -(gap_in + strip_in + label_w + 0.12)
    for sup, subs in GROUP_HIERARCHY.items():
        present = [g for g in subs if np.any(sorted_grps == g)]
        if not present:
            continue
        idx = np.where(np.isin(sorted_grps, present))[0]
        a, b = idx[0], idx[-1]
        ax.plot([fr(x_line)] * 2, [a - 0.5 + 0.4, b + 0.5 - 0.4],
                transform=ax.get_yaxis_transform(), color="0.35", lw=1.4,
                clip_on=False, solid_capstyle="butt")
        ax.annotate(SUPER_LABELS.get(sup, sup), xy=(fr(x_line), (a + b) / 2),
                    xycoords=ax.get_yaxis_transform(), xytext=(-6, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=fs + 0.5, fontweight="bold", style="italic",
                    color="0.2")


def draw_rdm(ax, rdm, sorted_grps, vrange, y_labels=False, fs=8.5):
    im = ax.imshow(rdm, cmap=CMAP, vmin=vrange[0], vmax=vrange[1],
                   aspect="equal", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    add_group_labels(ax, sorted_grps, y_labels=y_labels, fs=fs)
    return im


def draw_mds(ax, xy, colors, lim, alpha=0.9, s=30):
    ax.axhline(0, color="0.9", lw=0.8, zorder=0)
    ax.axvline(0, color="0.9", lw=0.8, zorder=0)
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=colors, s=s,
                    edgecolors="white", linewidths=0.5, alpha=alpha, zorder=2)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("0.8")
        sp.set_linewidth(0.8)
    return sc


def legend_handles(groups):
    present = [g for g in SORT_GROUP_ORDER if np.any(groups == g)]
    return [plt.Line2D([0], [0], marker="o", color="w",
                       markerfacecolor=GROUP_COLORS[g], markersize=9,
                       markeredgecolor="gray", markeredgewidth=0.5,
                       label=GROUP_LABELS.get(g, g)) for g in present]


def add_colorbar(fig, im, cax):
    cb = fig.colorbar(im, cax=cax, orientation="vertical")
    cb.set_label(COLOR_LABEL, fontsize=9)
    cb.ax.tick_params(labelsize=8)
    return cb


def save_gif(fig, update, n_frames, outpath):
    anim = animation.FuncAnimation(fig, update, frames=n_frames,
                                   interval=1000 / GIF_FPS, blit=False)
    anim.save(outpath, writer=animation.PillowWriter(fps=GIF_FPS), dpi=GIF_DPI)
    plt.close(fig)
    print(f"  saved: {outpath}")


# ================================================================== figures
def plot_combined_grid(sources, order, name, vrange, lim, outpath):
    """One SVG with ALL ROIs stacked vertically (V1, V4, IT). Each ROI shows
    its RDM + MDS at the key time points (KEY_TIMES_MS), so the time columns
    line up across ROIs. Frames outside a ROI's time range are grey."""
    order = [p for p in order if p in sources]
    if not order:
        print("  SKIP combined grid: no sources")
        return

    # common time axis = the ROI with the widest time range
    ref = max(order, key=lambda p: sources[p]["times"].max() - sources[p]["times"].min())
    ref_times = sources[ref]["times"]
    lo, hi = ref_times.min(), ref_times.max()
    key_times = [t for t in KEY_TIMES_MS if lo - TIME_TOL_MS <= t <= hi + TIME_TOL_MS]

    # nearest frame index per ROI for each key time, -1 if outside its range
    frame_idx = {lab: frame_index_map(key_times, sources[lab]["times"]) for lab in order}

    size, gap = GRID_SIZE, GRID_GAP
    left, right = 2.4, 0.95
    cbar_gap, cbar_w = 0.35, 0.16
    top, bottom = 0.9, 1.4
    block_title_h, mid_h, stress_h, block_pad = 0.5, 0.95, 0.45, 0.4
    block_h = block_title_h + size + mid_h + size + stress_h + block_pad

    n_cols = len(key_times)
    grid_w = n_cols * size + (n_cols - 1) * gap
    W = left + grid_w + cbar_gap + cbar_w + right
    H = top + len(order) * block_h + bottom

    fig = plt.figure(figsize=(W, H))

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    im = None
    for bi, lab in enumerate(order):
        s = sources[lab]
        block_top = H - top - bi * block_h

        fig.text(left / W, (block_top - 0.05) / H, lab,
                 fontsize=15, fontweight="bold", ha="left", va="top")

        y_rdm = block_top - block_title_h - size
        y_mds = y_rdm - mid_h - size
        ax_m0 = None

        for c, i in enumerate(frame_idx[lab]):
            x = left + c * (size + gap)
            ax_r = fig.add_axes(rect(x, y_rdm, size, size))
            ax_m = fig.add_axes(rect(x, y_mds, size, size))
            if c == 0:
                ax_m0 = ax_m

            rdm, xy, tlab, slab = frame_data(s, i)
            im = draw_rdm(ax_r, rdm, s["sorted_groups"], vrange,
                          y_labels=(c == 0), fs=7.5)
            ax_r.set_title(tlab, fontsize=10, fontweight="bold", pad=6)
            draw_mds(ax_m, xy, s["colors"], lim, alpha=point_alpha(s, i), s=14)
            ax_m.text(0.5, -0.03, slab, transform=ax_m.transAxes,
                      ha="center", va="top", fontsize=8)

        ax_m0.set_ylabel("MDS", fontsize=11, fontweight="bold", labelpad=8)

    # one colour bar spanning all ROI blocks
    cax = fig.add_axes(rect(left + grid_w + cbar_gap, bottom + 0.2,
                            cbar_w, H - top - bottom - 0.2))
    add_colorbar(fig, im, cax)

    fig.suptitle(f"{name}: RDM and MDS over time (key time points)",
                 fontsize=15, fontweight="bold", y=1 - 0.25 / H)
    add_footer(fig, sources[order[0]]["groups"], (W, H),
               legend_ncol=len(legend_handles(sources[order[0]]["groups"])))

    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  saved: {outpath}  ({len(order)} ROIs x {n_cols} key times)")


def plot_source_gif(s, vrange, lim, outpath):
    fig, rdm_axes, mds_axes, cax, dims = build_figure(1, size=4.4, left=2.6,
                                                      title_h=1.0, legend_h=1.0)
    ax_m, ax_d = rdm_axes[0], mds_axes[0]

    rdm, xy, tlab, slab = frame_data(s, 0)
    im = draw_rdm(ax_m, rdm, s["sorted_groups"], vrange, y_labels=True, fs=9)
    title_m = ax_m.set_title(f"RDM  |  {tlab}", fontsize=12, fontweight="bold", pad=8)
    sc = draw_mds(ax_d, xy, s["colors"], lim, alpha=point_alpha(s, 0), s=34)
    txt_d = ax_d.text(0.5, -0.03, slab, transform=ax_d.transAxes,
                      ha="center", va="top", fontsize=10)
    ax_d.set_title("MDS", fontsize=12, fontweight="bold", pad=6)

    add_colorbar(fig, im, cax)
    fig.suptitle(s["name"], fontsize=15, fontweight="bold", y=1 - 0.15 / dims[1])
    add_footer(fig, s["groups"], dims, legend_ncol=3)

    def update(i):
        rdm, xy, tlab, slab = frame_data(s, i)
        im.set_data(rdm)
        sc.set_offsets(xy)
        sc.set_alpha(point_alpha(s, i))
        title_m.set_text(f"RDM  |  {tlab}")
        txt_d.set_text(slab)
        return im, sc

    save_gif(fig, update, len(s["times"]), outpath)


def plot_multi_roi_gif(panels, order, name, vrange, lim, outpath):
    order = [p for p in order if p in panels]
    if len(order) < 2:
        print(f"  SKIP {name}: fewer than 2 panels")
        return

    # reference time axis = the panel with the widest time range
    ref = max(order, key=lambda p: panels[p]["times"].max() - panels[p]["times"].min())
    ref_times = panels[ref]["times"]
    frame_map = {lab: frame_index_map(ref_times, panels[lab]["times"]) for lab in order}

    n = len(order)
    fig, rdm_axes, mds_axes, cax, dims = build_figure(n, size=4.0, gap=0.4, left=2.6,
                                                      title_h=1.2, legend_h=0.95)
    handles = {}
    im_ref = None
    for col, lab in enumerate(order):
        s = panels[lab]
        i0 = frame_map[lab][0]
        rdm, xy, tlab, slab = frame_data(s, i0)
        im = draw_rdm(rdm_axes[col], rdm, s["sorted_groups"], vrange,
                      y_labels=(col == 0), fs=9)
        tm = rdm_axes[col].set_title(f"{lab}\n{tlab}", fontsize=12, fontweight="bold", pad=8)
        sc = draw_mds(mds_axes[col], xy, s["colors"], lim, alpha=point_alpha(s, i0), s=30)
        sm = mds_axes[col].text(0.5, -0.03, slab, transform=mds_axes[col].transAxes,
                                ha="center", va="top", fontsize=10)
        handles[lab] = (im, tm, sc, sm)
        im_ref = im

    mds_axes[0].set_ylabel("MDS", fontsize=12, fontweight="bold", labelpad=8)
    sup = fig.suptitle(f"{name}  |  reference t = {ref_times[0]:.0f} ms",
                       fontsize=15, fontweight="bold", y=1 - 0.15 / dims[1])
    add_colorbar(fig, im_ref, cax)
    add_footer(fig, panels[order[0]]["groups"], dims,
               legend_ncol=len(legend_handles(panels[order[0]]["groups"])))

    def update(f):
        for lab in order:
            s = panels[lab]
            i = frame_map[lab][f]
            rdm, xy, tlab, slab = frame_data(s, i)
            im, tm, sc, sm = handles[lab]
            im.set_data(rdm)
            tm.set_text(f"{lab}\n{tlab}")
            sc.set_offsets(xy)
            sc.set_alpha(point_alpha(s, i))
            sm.set_text(slab)
        sup.set_text(f"{name}  |  reference t = {ref_times[f]:.0f} ms")

    save_gif(fig, update, len(ref_times), outpath)


# ================================================================== main
def parse_args():
    p = argparse.ArgumentParser(description="RDM and MDS movies for one run")
    p.add_argument("--run-id", required=True,
                   help="run name; outputs go to BASE_SAVEDIR/<run-id>/")
    p.add_argument("--sources", required=True,
                   help='JSON dict {"name": "/path/to/file.pkl", ...}')
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    savedir = os.path.join(BASE_SAVEDIR, args.run_id)
    os.makedirs(savedir, exist_ok=True)
    print(f"Run: {args.run_id}\nOutput: {savedir}")

    # 1. load -------------------------------------------------------
    sources = {}
    for name, path in json.loads(args.sources).items():
        label = name.replace("_restandardized", "")   # V1_restandardized -> V1
        if not os.path.exists(path):
            print(f"SKIP {label}: {path} not found")
            continue
        print(f"\nLoading {label}")
        sources[label] = load_source(path, label)
    if not sources:
        raise SystemExit("No sources found.")
    all_srcs = list(sources.values())

    # 2. stable MDS per source (aligned frames, no rescaling) -------
    for s in all_srcs:
        print(f"\nMDS: {s['name']}")
        coords, s["stress"] = mds_series(s["rdms"], SMOOTH_SIGMA)
        s["coords"] = align_sequential(coords)          # frame k aligned to frame k-1
        s["xy"] = normalize_per_frame(s["coords"])      # same size every frame (shape only)

    # 3. one axis limit for the whole run ---------------------------
    lim = 1.1 * max(float(np.abs(s["xy"]).max()) for s in all_srcs)
    print(f"\nMDS axis limit (shared): +/-{lim:.3f}")

    # 4. per-frame rank transform for display ---------------------------
    rank_transform(all_srcs)
    vrange = (0.0, 1.0)
    print("Colour scale: per-frame rank of 1 - r (0 to 1)")

    # 5. save coordinates for reuse ---------------------------------
    for s in all_srcs:
        np.savez(f"{savedir}/{args.run_id}_{s['name']}_mds_coords.npz",
                 coords=s["coords"], xy=s["xy"], stress=s["stress"],
                 times=s["times"], categories=s["categories"], groups=s["groups"])

    # 6. figures ----------------------------------------------------
    print("\nFigures:")
    plot_combined_grid(sources, ROI_ORDER, args.run_id, vrange, lim,
                       f"{savedir}/{args.run_id}_combined_grid.svg")
    for s in all_srcs:
        plot_source_gif(s, vrange, lim,
                        f"{savedir}/{args.run_id}_{s['name']}_combined_movie.gif")

    plot_multi_roi_gif(sources, ROI_ORDER, args.run_id, vrange, lim,
                       f"{savedir}/{args.run_id}_V1_V4_IT_multi_roi_movie.gif")

    print(f"\nDone. Results in: {savedir}")