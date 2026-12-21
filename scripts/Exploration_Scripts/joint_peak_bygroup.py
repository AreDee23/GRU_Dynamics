import os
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

# Window in which the peak is searched. None = all bins.
# Use the same window as the mean analysis so the two are comparable.
PEAK_WINDOW_MS = (50, 250)

COLORS = {"IT": "#004D99", "V4": "#FF8C00", "Joint": "#228B22"}
PREFIX = "peak"


# ---- Loading and peak recall -----------------------------------------------

def load_results(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def peak_recall(results, window=None):
    """Per-category peak recall over the chosen window.
    rdms: [n_times, n_categories]. Returns (peak values, peak times in ms)."""
    rdms = np.asarray(results["rdms"])
    cats = np.asarray(results["categories"])
    times = np.asarray(results["times"]) if "times" in results else None

    if window is not None:
        if times is None:
            raise KeyError("results.pkl has no 'times' key; set PEAK_WINDOW_MS = None "
                           "or add the time axis to the file.")
        mask = (times >= window[0]) & (times <= window[1])
        if not mask.any():
            raise ValueError(f"No time bins in window {window}.")
        rdms = rdms[mask]
        times = times[mask]

    idx = rdms.argmax(axis=0)
    peak = pd.Series(rdms.max(axis=0), index=cats)
    peak_t = pd.Series(times[idx] if times is not None else idx, index=cats)
    return peak, peak_t


def build_tables(peaks, peak_times):
    """Align all models to IT's category order and check nothing is missing."""
    ref = peaks["IT"].index
    for name, s in peaks.items():
        if set(s.index) != set(ref):
            raise ValueError(f"Category mismatch between IT and {name}.")
    table = pd.DataFrame({name: s.reindex(ref) for name, s in peaks.items()})
    table.index.name = "category"
    time_table = pd.DataFrame({name: s.reindex(ref) for name, s in peak_times.items()})
    time_table.columns = [f"{c}_peak_ms" for c in time_table.columns]
    return table, time_table


# ---- Grouping and sorting --------------------------------------------------

def add_groups_and_sort(table, time_table, meta_csv):
    meta = pd.read_csv(meta_csv)
    groups = get_category_groups(meta, table.index.values)

    table = table.copy()
    table["group"] = groups
    if (table["group"] == "other").any():
        print("WARNING: some categories fell into 'other'. Check the metadata flags.")

    table["delta"] = table["Joint"] - table[["IT", "V4"]].max(axis=1)
    table = pd.concat([table, time_table], axis=1)
    table.index.name = "category"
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


def shade_groups(ax, spans, y_top):
    for g, lo, hi, n in spans:
        ax.axvspan(lo - 0.5, hi + 0.5, color=GROUP_COLORS[g], alpha=0.10, zorder=0)
        ax.axvline(hi + 0.5, color="gray", linewidth=0.8, linestyle=":")
        ax.text((lo + hi) / 2, y_top, f"{GROUP_LABELS[g]} (n={n})",
                ha="center", va="bottom", fontsize=10, fontweight="bold")


# ---- Plots -----------------------------------------------------------------

def plot_grouped_bars(table, spans, out_path, window_label):
    x = np.arange(len(table))
    w = 0.27
    fig, ax = plt.subplots(figsize=(22, 8))

    top = table[["IT", "V4", "Joint"]].max().max() * 1.12
    shade_groups(ax, spans, top * 0.97)

    ax.bar(x - w, table["IT"], w, label="IT", color=COLORS["IT"], zorder=2)
    ax.bar(x, table["V4"], w, label="V4", color=COLORS["V4"], zorder=2)
    ax.bar(x + w, table["Joint"], w, label="Joint V4+IT", color=COLORS["Joint"], zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(table["category"], rotation=90, fontsize=8)
    ax.set_xlim(-0.6, len(table) - 0.4)
    ax.set_ylim(0, top)
    ax.set_ylabel("Peak recall", fontsize=13)
    ax.set_xlabel("Category (grouped by semantic group)", fontsize=12)
    ax.set_title(f"Peak category recall by semantic group ({window_label})", fontsize=15, pad=25)
    ax.grid(axis="y", linestyle="--", alpha=0.6, zorder=1)
    ax.legend(fontsize=11, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_path}")


def plot_delta(table, spans, out_path, window_label):
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(22, 6))
    ymax = np.abs(table["delta"]).max() * 1.25
    shade_groups(ax, spans, ymax * 0.97)

    colors = np.where(table["delta"] >= 0, COLORS["Joint"], "#C0392B")
    ax.bar(x, table["delta"], color=colors, zorder=2)
    ax.axhline(0, color="black", linewidth=0.8, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(table["category"], rotation=90, fontsize=8)
    ax.set_xlim(-0.6, len(table) - 0.4)
    ax.set_ylim(-ymax, ymax)
    ax.set_ylabel("Joint − max(IT, V4)", fontsize=12)
    ax.set_xlabel("Category (grouped by semantic group)", fontsize=12)
    ax.set_title(f"Joint minus best single area, peak recall ({window_label})", fontsize=14, pad=25)
    ax.grid(axis="y", linestyle="--", alpha=0.6, zorder=1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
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
    print("\n=== Per-group summary (peak recall) ===")
    print(summary.round(3).to_string(index=False))
    print(f"\nTotal categories: {total['n']}  |  joint best: {total['joint_best']}  "
          f"IT best: {total['IT_best']}  V4 best: {total['V4_best']}")
    return summary


# ---- Main ------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    peaks, peak_times = {}, {}
    for name, path in RESULTS.items():
        peaks[name], peak_times[name] = peak_recall(load_results(path), PEAK_WINDOW_MS)

    table, time_table = build_tables(peaks, peak_times)
    table = add_groups_and_sort(table, time_table, META_CSV)

    window_label = (f"{PEAK_WINDOW_MS[0]}–{PEAK_WINDOW_MS[1]} ms"
                    if PEAK_WINDOW_MS else "all time bins")
    spans = group_spans(table)

    plot_grouped_bars(table, spans,
                      os.path.join(OUT_DIR, f"{PREFIX}_by_semantic_group_IT_V4_joint.png"),
                      window_label)
    plot_delta(table, spans,
               os.path.join(OUT_DIR, f"{PREFIX}_delta_joint_vs_best_single.png"),
               window_label)

    table.to_csv(os.path.join(OUT_DIR, f"{PREFIX}_recall_by_category.csv"), index=False)
    summary = group_summary(table)
    summary.to_csv(os.path.join(OUT_DIR, f"{PREFIX}_recall_group_summary.csv"), index=False)


if __name__ == "__main__":
    main()