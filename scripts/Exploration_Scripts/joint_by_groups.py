import pickle
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semantic_groups import (get_category_groups, GROUP_ORDER,
                             GROUP_LABELS, GROUP_COLORS)

# ---- Paths -----------------------------------------------------------------
BASE = "/share/klab/danthes/rdaubert/GRU"
RESULTS = {
    "IT": f"{BASE}/results/rnn_decoding/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_IT/results.pkl",
    "V4": f"{BASE}/results/rnn_decoding/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_V4/results.pkl",
    "Joint": f"{BASE}/results/rnn_decoding/rnn_decoding_joint_v4_it_-50-350_loss_at_all_TS_IT/results.pkl",
}
META_CSV = f"{BASE}/datasets/stimulus_information.csv"
OUT_DIR = f"{BASE}/results/model_performance"

# Time window for the mean. None = all bins (as in the original script).
# Recommended: (50, 250) ms. Requires a 'times' key in results.pkl.
MEAN_WINDOW_MS = (None)

COLORS = {"IT": "#004D99", "V4": "#FF8C00", "Joint": "#228B22"}


# ---- Loading and recall ----------------------------------------------------

def load_results(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def mean_recall(results, window=None):
    """Mean per-category recall over the chosen window.
    rdms: [n_times, n_categories]."""
    rdms = np.asarray(results["rdms"])
    cats = np.asarray(results["categories"])

    return pd.Series(rdms.mean(axis=0), index=cats)


def build_table(means):
    """Align all models to IT's category order and check nothing is missing."""
    ref = means["IT"].index
    for name, s in means.items():
        if set(s.index) != set(ref):
            raise ValueError(f"Category mismatch between IT and {name}.")
    table = pd.DataFrame({name: s.reindex(ref) for name, s in means.items()})
    table.index.name = "category"
    return table


# ---- Grouping and sorting --------------------------------------------------

def add_groups_and_sort(table, meta_csv):
    meta = pd.read_csv(meta_csv)
    groups = get_category_groups(meta, table.index.values)
    table = table.copy()
    table["group"] = groups
    if (table["group"] == "other").any():
        print("WARNING: some categories fell into 'other'. Check the metadata flags.")

    table["delta"] = table["Joint"] - table[["IT", "V4"]].max(axis=1)
    table = table.reset_index()
    table["gidx"] = table["group"].map(GROUP_ORDER.index)
    table = table.sort_values(["gidx", "category"]).drop(columns="gidx")
    return table.reset_index(drop=True)


def group_spans(table):
    """(group, first_idx, last_idx, n) for each group present, in order."""
    spans = []
    for g in GROUP_ORDER:
        idx = np.where(table["group"].values == g)[0]
        if len(idx):
            spans.append((g, idx.min(), idx.max(), len(idx)))
    return spans

def shade_groups(ax, spans):
    """Shade each group and put its heading above the axes.
    Headings sit in axes-fraction coordinates, so they never overlap bars.
    Adjacent headings alternate height so narrow groups don't collide."""
    trans = ax.get_xaxis_transform()  # x = data, y = axes fraction
    for i, (g, lo, hi, n) in enumerate(spans):
        ax.axvspan(lo - 0.5, hi + 0.5, color=GROUP_COLORS[g], alpha=0.10, zorder=0)
        if i > 0:
            ax.axvline(lo - 0.5, color="gray", linewidth=0.8, linestyle=":", zorder=1)
        y = 1.01 if i % 2 == 0 else 1.09
        ax.text((lo + hi) / 2, y, f"{GROUP_LABELS[g]}\n(n={n})",
                transform=trans, ha="center", va="bottom",
                fontsize=11, fontweight="bold", clip_on=False)


def plot_grouped_bars(table, spans, out_path, window_label):
    x = np.arange(len(table))
    w = 0.27
    fig, ax = plt.subplots(figsize=(28, 10))

    top = table[["IT", "V4", "Joint"]].max().max() * 1.05
    ax.bar(x - w, table["IT"], w, label="IT", color=COLORS["IT"], zorder=2)
    ax.bar(x, table["V4"], w, label="V4", color=COLORS["V4"], zorder=2)
    ax.bar(x + w, table["Joint"], w, label="Joint V4+IT", color=COLORS["Joint"], zorder=2)
    shade_groups(ax, spans)

    ax.set_xticks(x)
    ax.set_xticklabels(table["category"], rotation=90, fontsize=10)
    ax.set_xlim(-0.6, len(table) - 0.4)
    ax.set_ylim(0, top)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_ylabel("Mean recall", fontsize=14)
    ax.set_xlabel("Category (grouped by semantic group)", fontsize=13)
    ax.set_title(f"Mean category recall by semantic group",
                 fontsize=16, pad=70)
    ax.grid(axis="y", linestyle="--", alpha=0.6, zorder=1)
    ax.legend(fontsize=12, loc="upper right")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def plot_delta(table, spans, out_path, window_label=None):
    from matplotlib.patches import Patch

    x = np.arange(len(table))
    ymax = np.abs(table["delta"]).max() * 1.2
    fig, ax = plt.subplots(figsize=(28, 8))

    # Colour only by which model is best.
    # delta >= 0: joint is best (or tied) -> joint colour (green)
    # delta <  0: a single area is best -> IT (blue) or V4 (orange)
    single_better = table["delta"] < 0
    v4_is_best_single = table["V4"] > table["IT"]
    bar_colors = np.where(
        ~single_better, COLORS["Joint"],
        np.where(v4_is_best_single, COLORS["V4"], COLORS["IT"]),
    )

    ax.bar(x, table["delta"], color=bar_colors, zorder=2)
    ax.axhline(0, color="black", linewidth=0.8, zorder=3)
    shade_groups(ax, spans)

    ax.set_xticks(x)
    ax.set_xticklabels(table["category"], rotation=90, fontsize=10)
    ax.set_xlim(-0.6, len(table) - 0.4)
    ax.set_ylim(-ymax, ymax)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_ylabel("Joint − max(IT, V4)", fontsize=13)
    ax.set_xlabel("Category (grouped by semantic group)", fontsize=13)
    ax.set_title("Joint V4+IT minus best single area, mean recall",
                 fontsize=16, pad=70)
    ax.grid(axis="y", linestyle="--", alpha=0.6, zorder=1)

    handles = [
        Patch(facecolor=COLORS["Joint"], label="Joint best"),
        Patch(facecolor=COLORS["IT"], label="IT best"),
        Patch(facecolor=COLORS["V4"], label="V4 best)"),
    ]
    ax.legend(handles=handles, fontsize=12, loc="upper right")

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


# ---- Summary ---------------------------------------------------------------

def group_summary(table):
    rows = []
    best_col = table[["IT", "V4", "Joint"]].idxmax(axis=1)
    for g in GROUP_ORDER:
        mask = table["group"] == g
        if not mask.any():
            continue
        sub = table[mask]
        b = best_col[mask]
        rows.append({
            "group": GROUP_LABELS[g],
            "n": int(mask.sum()),
            "mean_IT": sub["IT"].mean(),
            "mean_V4": sub["V4"].mean(),
            "mean_Joint": sub["Joint"].mean(),
            "mean_delta": sub["delta"].mean(),
            "joint_best": int((b == "Joint").sum()),
            "IT_best": int((b == "IT").sum()),
            "V4_best": int((b == "V4").sum()),
        })
    summary = pd.DataFrame(rows)
    total = summary[["n", "joint_best", "IT_best", "V4_best"]].sum()
    print("\n=== Per-group summary ===")
    print(summary.round(3).to_string(index=False))
    print(f"\nTotal categories: {total['n']}  |  joint best: {total['joint_best']}  "
          f"IT best: {total['IT_best']}  V4 best: {total['V4_best']}")
    return summary


# ---- Main ------------------------------------------------------------------

def main():
    import os
    os.makedirs(OUT_DIR, exist_ok=True)

    means = {name: mean_recall(load_results(path), MEAN_WINDOW_MS)
             for name, path in RESULTS.items()}
    table = build_table(means)
    table = add_groups_and_sort(table, META_CSV)

    window_label = (f"{MEAN_WINDOW_MS[0]}–{MEAN_WINDOW_MS[1]} ms"
                    if MEAN_WINDOW_MS else "all time bins")
    spans = group_spans(table)

    plot_grouped_bars(table, spans,
                      os.path.join(OUT_DIR, "mean_by_semantic_group_IT_V4_joint.png"),
                      window_label)
    plot_delta(table, spans,
               os.path.join(OUT_DIR, "mean_delta_joint_vs_best_single.png"),
               window_label)

    table.to_csv(os.path.join(OUT_DIR, "mean_recall_by_category.csv"), index=False)
    summary = group_summary(table)
    summary.to_csv(os.path.join(OUT_DIR, "mean_recall_group_summary.csv"), index=False)


if __name__ == "__main__":
    main()