"""
rdm_movie.py
------------
Top-level script: loads a brain RDM source, runs MDS + Procrustes alignment,
and produces:
  1. A static grid of frames at key timepoints (RDM heatmap + MDS scatter)
  2. An animated GIF scrubbing through all timepoints
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from rdm_sources import load_brain_rdm, validate_rdm_source, load_gru_hidden_rdm

from semantic_groups import (get_category_groups, colors_for_groups,
                              GROUP_LABELS, GROUP_ORDER, GROUP_COLORS)
from mds_projection import compute_mds_timeseries, rescale_for_display

# ================================================================== SETTINGS
RESULTS_DIR = "/share/klab/danthes/rdaubert/GRU/results/rdms"
META_CSV    = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"
SAVEDIR     = "/share/klab/danthes/rdaubert/GRU/scripts/Visualizations/Vis_results/rdm_movies"

ROI_FILES = {
    "V1_restandardized": f"{RESULTS_DIR}/V1_rdms_restandardized_1.pkl",
    "V4_restandardized": f"{RESULTS_DIR}/V4_rdms_restandardized_1.pkl",
    "IT_restandardized": f"{RESULTS_DIR}/IT_rdms_restandardized_1.pkl",
    "GRU_hidden_fold0": f"{RESULTS_DIR}/default_GRU_hidden_fold0_rdms.pkl",
    "GRU_hidden_avg_IT": f"{RESULTS_DIR}/monkeyF_rnn_lfp_bigT_IT_GRU_averaged_rdms.pkl",
    "GRU_hidden_avg_V4": f"{RESULTS_DIR}/monkeyF_rnn_lfp_bigT_V4_GRU_averaged_rdms.pkl",
    "GRU_hidden_avg_V1": f"{RESULTS_DIR}/monkeyF_rnn_lfp_bigT_V1_GRU_averaged_rdms.pkl"

}

# ---- SET KEY TIMES MANUALLY FOR EACH SOURCE ----

KEY_TIMES_PER_SOURCE = {
    "V1_restandardized":  [-40, 0, 50, 80, 100, 110, 140, 150, 170, 200, 230, 240, 300, 395],
    "V4_restandardized":  [-40, 0, 50, 80, 100, 110, 140, 150, 170, 200, 230, 240, 300, 395],
    "IT_restandardized":  [-40, 0, 50, 80, 100, 110, 140, 150, 170, 200, 230, 240, 300, 395],
    "GRU_hidden_fold0":   [-40, 0, 50, 80, 100, 110, 140, 150, 170, 200, 230, 240, 300, 395],
    "GRU_hidden_avg_IT":  [-40, 0, 50, 80, 100, 110, 140, 150, 170, 200, 230, 240, 300, 395],
    "GRU_hidden_avg_V4":  [-40, 0, 50, 80, 100, 110, 140, 150, 170, 200, 230, 240, 300, 395],
    "GRU_hidden_avg_V1":  [-40, 0, 50, 80, 100, 110, 140, 150, 170, 200, 230, 240, 300, 395],
}


os.makedirs(SAVEDIR, exist_ok=True)
meta = pd.read_csv(META_CSV)

# semantic sort order for RDM heatmap rows/cols
# animate first (top-left), inanimate last (bottom-right)
SORT_GROUP_ORDER = [
    "body_parts",
    "human_face",
    "mammal",
    "non_mammal",
    "inanimate_natural",
    "inanimate_manmade",
    "other",
]


def get_sort_indices(categories, groups):
    """Sort categories by semantic group order defined in SORT_GROUP_ORDER."""
    sort_key = {g: i for i, g in enumerate(SORT_GROUP_ORDER)}
    idx = sorted(range(len(categories)),
                 key=lambda i: (sort_key.get(groups[i], 99), categories[i]))
    return np.array(idx)


def process_one_source(pkl_path, source_name):
    print(f"\n{'='*60}")
    print(f"Processing source: {source_name}")
    print(f"{'='*60}")

    # ---- Get key times for this source ----
    key_times_ms = KEY_TIMES_PER_SOURCE[source_name]
    print(f"Using key times: {key_times_ms}")

    # ---------------------------------------------------- load + validate
    # CHECK: If the filename contains 'GRU', use the GRU loader
    if "GRU" in source_name or "GRU" in pkl_path:
        data = load_gru_hidden_rdm(pkl_path, source_name=source_name)
        print("Used GRU loader")
    else:
        data = load_brain_rdm(pkl_path, source_name=source_name)
        print("Used Brain loader")

    validate_rdm_source(data)

    rdms       = data["rdms"]
    times      = data["times"]
    categories = data["categories"]

    # ---------------------------------------------------- semantic groups
    groups   = get_category_groups(meta, categories)
    colors   = colors_for_groups(groups)
    sort_idx = get_sort_indices(categories, groups)

    # ---------------------------------------------------- MDS + alignment
    print("\nRunning MDS per timepoint...")
    coords, stress = compute_mds_timeseries(rdms, n_components=2)
    coords = rescale_for_display(coords, target_radius=1.0)

    np.savez(
        f"{SAVEDIR}/{source_name}_mds_coords.npz",
        coords=coords, stress=stress, times=times,
        categories=categories, groups=groups,
    )
    print(f"saved MDS coords: {source_name}_mds_coords.npz")

    # ---------------------------------------------------- plots
    plot_static_grid(rdms, coords, times, colors, groups,
                     sort_idx, categories, source_name, key_times_ms)
    plot_animated_gif(coords, times, colors, groups, source_name, stress)

    return coords, times, colors, groups


def plot_static_grid(rdms, coords, times, colors, groups,
                     sort_idx, categories, source_name, key_times_ms):
    """Two-row grid: RDM heatmap (top, sorted by semantic group) +
    MDS scatter (bottom, colored by semantic groups).
    """
    n_panels    = len(key_times_ms)
    sorted_cats = categories[sort_idx]
    sorted_grps = groups[sort_idx]

    fig, axes = plt.subplots(2, n_panels, figsize=(2.6 * n_panels, 6.0),
                             gridspec_kw={"height_ratios": [1, 1]})

    for col, t_ms in enumerate(key_times_ms):
        t_idx = np.argmin(np.abs(times - t_ms))

        # ---- row 0: RDM heatmap sorted by semantic group
        ax_mat  = axes[0, col]
        rdm_s   = rdms[t_idx][np.ix_(sort_idx, sort_idx)]
        ax_mat.imshow(rdm_s, cmap="viridis", aspect="equal")
        ax_mat.set_title(f"{times[t_idx]:.0f} ms", fontsize=10)
        ax_mat.set_xticks([])
        ax_mat.set_yticks([])

        # draw white boundary lines between groups
        prev_grp = sorted_grps[0]
        for i, grp in enumerate(sorted_grps[1:], start=1):
            if grp != prev_grp:
                ax_mat.axhline(i - 0.5, color="white", lw=0.8, alpha=0.8)
                ax_mat.axvline(i - 0.5, color="white", lw=0.8, alpha=0.8)
            prev_grp = grp

        # group labels on first column only
        if col == 0:
            prev_grp  = None
            grp_start = 0
            for i, grp in enumerate(sorted_grps):
                if grp != prev_grp:
                    if prev_grp is not None:
                        mid = (grp_start + i - 1) / 2
                        ax_mat.text(-0.03, mid,
                                    GROUP_LABELS.get(prev_grp, prev_grp),
                                    ha="right", va="center",
                                    transform=ax_mat.get_yaxis_transform(),
                                    fontsize=6, color="black")
                    grp_start = i
                    prev_grp  = grp
            # last group
            mid = (grp_start + len(sorted_grps) - 1) / 2
            ax_mat.text(-0.03, mid,
                        GROUP_LABELS.get(prev_grp, prev_grp),
                        ha="right", va="center",
                        transform=ax_mat.get_yaxis_transform(),
                        fontsize=6, color="black")

        # ---- row 1: MDS scatter
        ax_mds = axes[1, col]
        xy = coords[t_idx]
        ax_mds.scatter(xy[:, 0], xy[:, 1], c=colors, s=24,
                       edgecolors="white", linewidths=0.3)
        ax_mds.set_xticks([])
        ax_mds.set_yticks([])
        ax_mds.set_aspect("equal")
        for spine in ax_mds.spines.values():
            spine.set_visible(False)

    axes[0, 0].set_ylabel("RDM\n(sorted)", fontsize=10)
    axes[1, 0].set_ylabel("MDS", fontsize=10)

    # shared legend
    present_groups = [g for g in SORT_GROUP_ORDER if (groups == g).any()]
    handles = [plt.Line2D([0], [0], marker="o", color="w",
                          markerfacecolor=GROUP_COLORS[g], markersize=8,
                          label=GROUP_LABELS[g])
              for g in present_groups]
    fig.legend(handles=handles, loc="center right",
              bbox_to_anchor=(1.12, 0.5), fontsize=9)

    fig.suptitle(f"{source_name} — RDM and MDS projection over time",
                 fontsize=13)
    plt.tight_layout()
    savepath = f"{SAVEDIR}/{source_name}_mds_grid_results.svg"
    plt.savefig(savepath, bbox_inches="tight", dpi=150)
    print(f"saved static grid: {savepath}")
    plt.close(fig)


def plot_animated_gif(coords, times, colors, groups, source_name, stress):
    """Animated GIF scrubbing through all timepoints."""
    fig, ax = plt.subplots(figsize=(6, 6))

    scat  = ax.scatter(coords[0, :, 0], coords[0, :, 1],
                       c=colors, s=35, edgecolors="white", linewidths=0.4)
    title = ax.set_title(f"{times[0]:.0f} ms", fontsize=13)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    margin = 1.3
    ax.set_xlim(-margin, margin)
    ax.set_ylim(-margin, margin)
    for spine in ax.spines.values():
        spine.set_visible(False)

    present_groups = [g for g in SORT_GROUP_ORDER if (groups == g).any()]
    handles = [plt.Line2D([0], [0], marker="o", color="w",
                          markerfacecolor=GROUP_COLORS[g], markersize=8,
                          label=GROUP_LABELS[g])
              for g in present_groups]
    ax.legend(handles=handles, loc="upper left",
             bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)

    def update(frame):
        scat.set_offsets(coords[frame])
        title.set_text(f"{times[frame]:.0f} ms  (stress={stress[frame]:.1f})")
        return scat, title

    anim = animation.FuncAnimation(
        fig, update, frames=len(times), interval=120, blit=False
    )
    savepath = f"{SAVEDIR}/{source_name}_mds_movie.gif"
    anim.save(savepath, writer="pillow", fps=8)
    print(f"saved animated gif: {savepath}")
    plt.close(fig)


# ================================================================== run
if __name__ == "__main__":
    for roi_name, pkl_path in ROI_FILES.items():
        if not os.path.exists(pkl_path):
            print(f"SKIP {roi_name}: {pkl_path} not found")
            continue
        process_one_source(pkl_path, source_name=roi_name)

    print(f"\nAll done. Outputs in: {SAVEDIR}")