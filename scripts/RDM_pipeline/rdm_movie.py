"""
rdm_movie.py
------------
One run per call (see SLURM script). For each source in --sources:
  1. Loads the RDMs (brain or GRU, chosen from the FILE NAME)
  2. Computes a stable MDS per frame on raw correlation distances
     (warm-started, aligned to one reference, no rescaling)

Writes into BASE_SAVEDIR/<run-id>/:
  - <run-id>_<label>_grid.svg               RDM + MDS at key timepoints
  - <run-id>_<label>_combined_movie.gif     RDM + MDS animation for one source
  - <run-id>_V1_V4_IT_multi_roi_movie.gif   V1 / V4 / IT side by side, synced

Display conventions (state these in captions):
  - RDM colour: raw correlation distance (1 - r). One colour range for the
    whole run, from percentiles of all frames and sources.
  - MDS: raw coordinates in correlation-distance units, one axis limit for
    the whole run. Positions are not rescaled per frame.
  - Normalised stress (Kruskal stress-1) is printed under each MDS panel.
    Frames above STRESS_POOR are drawn faded and labelled "poor fit".
  - Frames outside a panel's time range are shown as "no data" (grey).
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

from rdm_sources import load_brain_rdm, load_gru_hidden_rdm, validate_rdm_source
from semantic_groups import get_category_groups, colors_for_groups, GROUP_LABELS, GROUP_COLORS
from mds_projection import compute_mds_timeseries

# ================================================================== SETTINGS
BASE_SAVEDIR = "/share/klab/danthes/rdaubert/GRU/scripts/Visualizations/Vis_results/rdm_movies"
META_CSV = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"

GIF_FPS = 8
GIF_DPI = 110
TIME_TOL_MS = 10
COLOR_PERCENTILES = (1, 99)
COLOR_LABEL = "correlation distance (1 - r)"
STRESS_POOR = 0.2          # normalised stress above this = unreliable 2D frame
ROI_ORDER = ["V1", "V4", "IT"]
KEY_TIMES_MS = [-50, -40, 0, 50, 80, 100, 110, 140, 150, 170, 200, 230, 240,
                300, 350, 395]
MDS_SCALE = "frame"     # "frame" = static size per frame; "shared" = real size
SMOOTH_SIGMA = 2.0      # temporal smoothing of RDMs for MDS, in frames (0 = off)


GROUP_HIERARCHY = {
    "human": ["body_parts", "human_face"],
    "animal": ["mammal", "non_mammal"],
    "natural": ["inanimate_natural"],
    "artificial": ["inanimate_manmade"],
}
SORT_GROUP_ORDER = [g for subs in GROUP_HIERARCHY.values() for g in subs] + ["other"]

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


def color_range(sources):
    """Percentile colour range over the upper triangle of all frames of all sources."""
    vals = []
    for s in sources:
        r = s["rdms"]
        iu = np.triu_indices(r.shape[1], k=1)
        vals.append(r[:, iu[0], iu[1]].ravel())
    lo, hi = np.percentile(np.concatenate(vals), COLOR_PERCENTILES)
    return float(lo), float(hi)


def frame_index_map(ref_times, panel_times):
    """Nearest panel frame for each reference frame, or -1 if outside the
    panel's time range (plus half a step)."""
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
    rdm = s["rdms"][i][np.ix_(s["sort_idx"], s["sort_idx"])]
    st = float(s["stress"][i])
    flag = "  (poor fit)" if st > STRESS_POOR else ""
    return (rdm, s["xy"][i],
            f"t = {s['times'][i]:.0f} ms",
            f"stress-1 {st:.2f}{flag}")

def point_alpha(s, i):
    """Full opacity for reliable frames, faded for poor fits, invisible for no data."""
    if i < 0:
        return 0.0
    return 0.25 if s["stress"][i] > STRESS_POOR else 0.9


# ================================================================== drawing helpers
def group_spans(sorted_grps):
    spans, start = [], 0
    for i in range(1, len(sorted_grps) + 1):
        if i == len(sorted_grps) or sorted_grps[i] != sorted_grps[start]:
            spans.append((sorted_grps[start], start, i - 1))
            start = i
    return spans


def add_group_labels(ax, sorted_grps, y_labels=True, x_labels=True):
    spans = group_spans(sorted_grps)
    for _, _, b in spans[:-1]:
        ax.axhline(b + 0.5, color="white", lw=1.2, alpha=0.95)
        ax.axvline(b + 0.5, color="white", lw=1.2, alpha=0.95)

    if y_labels:
        for grp, a, b in spans:
            ax.text(-0.06, (a + b) / 2, GROUP_LABELS.get(grp, grp),
                    ha="right", va="center", fontsize=7.5, fontweight="bold",
                    transform=ax.get_yaxis_transform())
        for super_grp, subs in GROUP_HIERARCHY.items():
            idx = np.where(np.isin(sorted_grps, subs))[0]
            if len(idx):
                ax.text(-0.30, (idx[0] + idx[-1]) / 2, super_grp,
                        ha="right", va="center", fontsize=8.5, fontweight="bold",
                        style="italic", color="dimgray",
                        transform=ax.get_yaxis_transform())

    if x_labels:
        for grp, a, b in spans:
            if b - a + 1 < 3:          # too narrow to print without overlap
                continue
            ax.text((a + b) / 2, -0.05, GROUP_LABELS.get(grp, grp),
                    ha="right", va="top", rotation=40, rotation_mode="anchor",
                    fontsize=7.5, fontweight="bold",
                    transform=ax.get_xaxis_transform())


def draw_rdm(ax, rdm, sorted_grps, vrange, y_labels=False, x_labels=False):
    im = ax.imshow(rdm, cmap=CMAP, vmin=vrange[0], vmax=vrange[1],
                   aspect="equal", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    add_group_labels(ax, sorted_grps, y_labels=y_labels, x_labels=x_labels)
    return im


def draw_mds(ax, xy, colors, lim, alpha=0.9):
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=colors, s=30,
                    edgecolors="white", linewidths=0.5, alpha=alpha)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return sc


def legend_handles(groups):
    present = [g for g in SORT_GROUP_ORDER if np.any(groups == g)]
    return [plt.Line2D([0], [0], marker="o", color="w",
                       markerfacecolor=GROUP_COLORS[g], markersize=8,
                       markeredgecolor="gray", markeredgewidth=0.5,
                       label=GROUP_LABELS.get(g, g)) for g in present]


def add_colorbar(fig, im, rect):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(COLOR_LABEL, fontsize=8)
    cb.ax.tick_params(labelsize=7)


def add_bottom_legend(fig, groups, ncol=7):
    fig.legend(handles=legend_handles(groups), loc="lower center", ncol=ncol,
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0))


def save_gif(fig, update, n_frames, outpath):
    anim = animation.FuncAnimation(fig, update, frames=n_frames,
                                   interval=1000 / GIF_FPS, blit=False)
    anim.save(outpath, writer=animation.PillowWriter(fps=GIF_FPS), dpi=GIF_DPI)
    plt.close(fig)
    print(f"  saved: {outpath}")


# ================================================================== figures
def plot_static_grid(s, lim, vrange, outpath):
    times = s["times"]
    lo, hi = times.min(), times.max()
    key_times = [t for t in KEY_TIMES_MS if lo - TIME_TOL_MS <= t <= hi + TIME_TOL_MS]
    idxs = [int(np.argmin(np.abs(times - t))) for t in key_times]
    n = len(idxs)

    fig, axes = plt.subplots(2, n, figsize=(2.3 * n + 1.5, 6.6), squeeze=False)
    im = None
    for col, i in enumerate(idxs):
        rdm, xy, tlab, slab = frame_data(s, i)
        im = draw_rdm(axes[0, col], rdm, s["sorted_groups"], vrange,
                      y_labels=(col == 0), x_labels=False)
        axes[0, col].set_title(tlab, fontsize=9, fontweight="bold")
        draw_mds(axes[1, col], xy, s["colors"], lim, alpha=point_alpha(s, i))
        axes[1, col].text(0.5, -0.03, slab, transform=axes[1, col].transAxes,
                          ha="center", va="top", fontsize=7)

    axes[0, 0].set_ylabel("RDM (sorted by group)", fontsize=9)
    axes[1, 0].set_ylabel("MDS", fontsize=9)
    fig.suptitle(f"{s['name']}: RDM and MDS over time", fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.9, bottom=0.25,
                        hspace=0.45, wspace=0.2)
    add_colorbar(fig, im, [0.25, 0.135, 0.5, 0.015])
    add_bottom_legend(fig, s["groups"])
    fig.savefig(outpath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  saved: {outpath}")


def plot_source_gif(s, vrange, lim, outpath):
    fig, (ax_m, ax_d) = plt.subplots(2, 1, figsize=(5.5, 9.0))
    fig.subplots_adjust(left=0.12, right=0.95, top=0.92, bottom=0.12, hspace=0.3)

    rdm, xy, tlab, slab = frame_data(s, 0)
    im = draw_rdm(ax_m, rdm, s["sorted_groups"], vrange, y_labels=True, x_labels=True)
    title_m = ax_m.set_title(f"RDM | {tlab}", fontsize=11, fontweight="bold", pad=18)
    sc = draw_mds(ax_d, xy, s["colors"], lim, alpha=point_alpha(s, 0))
    title_d = ax_d.set_title(f"MDS | {slab}", fontsize=10)
    ax_d.legend(handles=legend_handles(s["groups"]), loc="upper right", fontsize=7,
                title="Semantic groups", title_fontsize=8, framealpha=0.95)

    add_colorbar(fig, im, [0.2, 0.04, 0.6, 0.012])
    fig.suptitle(s["name"], fontsize=13, fontweight="bold")

    def update(i):
        rdm, xy, tlab, slab = frame_data(s, i)
        im.set_data(rdm)
        sc.set_offsets(xy)
        sc.set_alpha(point_alpha(s, i))
        title_m.set_text(f"RDM | {tlab}")
        title_d.set_text(f"MDS | {slab}")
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
    fig, axes = plt.subplots(2, n, figsize=(4.3 * n + 1.4, 8.8), squeeze=False)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.87, bottom=0.22,
                        hspace=0.4, wspace=0.25)

    handles = {}
    im_ref = None
    for col, lab in enumerate(order):
        s = panels[lab]
        i0 = frame_map[lab][0]
        rdm, xy, tlab, slab = frame_data(s, i0)
        ax_m, ax_d = axes[0, col], axes[1, col]

        im = draw_rdm(ax_m, rdm, s["sorted_groups"], vrange,
                      y_labels=(col == 0), x_labels=True)
        tm = ax_m.set_title(f"{lab}\n{tlab}", fontsize=11, fontweight="bold")
        sc = draw_mds(ax_d, xy, s["colors"], lim, alpha=point_alpha(s, i0))
        sm = ax_d.text(0.5, -0.03, slab, transform=ax_d.transAxes,
                       ha="center", va="top", fontsize=8)
        handles[lab] = (im, tm, sc, sm)
        im_ref = im

    axes[0, 0].set_ylabel("RDM (sorted by group)", fontsize=10)
    axes[1, 0].set_ylabel("MDS", fontsize=10)
    sup = fig.suptitle(f"{name}  |  reference t = {ref_times[0]:.0f} ms",
                       fontsize=14, fontweight="bold")
    add_colorbar(fig, im_ref, [0.25, 0.12, 0.5, 0.015])
    add_bottom_legend(fig, panels[order[0]]["groups"])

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

    # 2. stable MDS per source (raw correlation distances, no rescaling) --
    for s in all_srcs:
        print(f"\nMDS: {s['name']}")
        s["coords"], s["stress"] = compute_mds_timeseries(s["rdms"], smooth_sigma=SMOOTH_SIGMA)

    # 3. one axis limit for the whole run, in correlation-distance units --
    for s in all_srcs:
        s["xy"] = s["coords"]
    lim = 1.1 * max(float(np.abs(s["xy"]).max()) for s in all_srcs)
    print(f"\nMDS axis limit (shared, correlation units): +/-{lim:.3f}")

    # 4. one colour range for the whole run -------------------------
    vrange = color_range(all_srcs)
    print(f"Colour range (shared, correlation distance): "
          f"{vrange[0]:.3f} to {vrange[1]:.3f}")

    # 5. save coordinates for reuse ---------------------------------
    for s in all_srcs:
        np.savez(f"{savedir}/{args.run_id}_{s['name']}_mds_coords.npz",
                 coords=s["coords"], stress=s["stress"],
                 times=s["times"], categories=s["categories"], groups=s["groups"])

    # 6. figures ----------------------------------------------------
    print("\nFigures:")
    for s in all_srcs:
        plot_static_grid(s, lim, vrange, f"{savedir}/{args.run_id}_{s['name']}_grid.svg")
        plot_source_gif(s, vrange, lim,
                        f"{savedir}/{args.run_id}_{s['name']}_combined_movie.gif")

    plot_multi_roi_gif(sources, ROI_ORDER, args.run_id, vrange, lim,
                       f"{savedir}/{args.run_id}_V1_V4_IT_multi_roi_movie.gif")

    print(f"\nDone. Results in: {savedir}")