"""
plot_group_members.py
---------------------
Per-category normalized separability for selected semantic groups.
Each member is drawn as a thin grey line, the group mean as a thick black
line, and each member's 75% onset as a coloured dot.

Diagnostic only: it does not change any saved results.
"""

import os
import pickle as pkl

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse the exact functions and paths from the emergence script
from Category_emergence_new import (
    GRU_ROI_RUN_NAMES, META, OUTPUT_DIR,
    compute_separability, normalize_across_categories,
)
from semantic_groups import get_category_groups

SOURCES = ["IT_gru", "V4_gru"]
GROUPS = ["human_face", "body_parts"]
DIAG_DIR = os.path.join(OUTPUT_DIR, "diagnostics")
os.makedirs(DIAG_DIR, exist_ok=True)

for src in SOURCES:
    with open(GRU_ROI_RUN_NAMES[src], "rb") as f:
        d = pkl.load(f)
    rdms = np.asarray(d["rdms"])
    times = np.asarray(d["times"], dtype=float)
    cats = np.asarray(d["categories"])

    sep_norm = normalize_across_categories(compute_separability(rdms))
    groups = np.asarray(get_category_groups(META, cats))

    # 75% onsets saved by the emergence script (one row per category)
    onset_df = pd.read_csv(os.path.join(OUTPUT_DIR, f"{src}_category_emergence.csv"))
    onset = onset_df.set_index("category")["onset_ms"]

    fig, axes = plt.subplots(1, len(GROUPS), figsize=(6 * len(GROUPS), 4.5), sharey=True)
    for ax, g in zip(np.atleast_1d(axes), GROUPS):
        idx = np.where(groups == g)[0]
        if len(idx) == 0:
            ax.set_title(f"{g}: no members")
            continue

        for c in idx:
            ax.plot(times, sep_norm[:, c], color="grey", lw=0.8, alpha=0.6)

            on = onset.get(cats[c], np.nan)
            if not np.isnan(on):
                k = np.where(np.isclose(times, on))[0]
                if len(k):
                    ax.scatter(on, sep_norm[k[0], c], s=25, zorder=5)

        ax.plot(times, sep_norm[:, idx].mean(axis=1), color="k", lw=2.2, label="group mean")
        ax.axvline(0, color="k", ls="--", lw=0.8)
        ax.axhline(0, color="grey", ls=":", lw=0.8)
        ax.set_title(f"{src}: {g} (n={len(idx)})", fontsize=10)
        ax.set_xlabel("time (ms)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")

        print(f"\n{src} / {g}: members and 75% onset (ms)")
        for c in idx:
            print(f"  {cats[c]:20s} {onset.get(cats[c], np.nan)}")

    np.atleast_1d(axes)[0].set_ylabel("normalized separability (z across categories)")
    fig.tight_layout()
    out = os.path.join(DIAG_DIR, f"{src}_group_members.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")