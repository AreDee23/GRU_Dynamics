import os
import pickle

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- Paths and settings ----------------------------------------------------
BASE = "/share/klab/danthes/rdaubert/GRU"
RESULTS = {
    "IT": f"{BASE}/results/rnn_decoding/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_IT/results.pkl",
    "V4": f"{BASE}/results/rnn_decoding/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_V4/results.pkl",
    "Joint V4+IT": f"{BASE}/results/rnn_decoding/rnn_decoding_joint_v4_it_-50-350_loss_at_all_TS_IT/results.pkl",
}
OUT_DIR = f"{BASE}/results/model_performance"

# None = all time bins (as in the original script).
WINDOW_MS = None

MODELS = list(RESULTS.keys())
COLORS = {"IT": "#004D99", "V4": "#FF8C00", "Joint V4+IT": "#228B22"}


# ---- Loading ---------------------------------------------------------------

def load_recall(path, window=None):
    """Return per-category peak and mean recall over the window.
    rdms: [n_times, n_categories]."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "rb") as f:
        res = pickle.load(f)
    if "rdms" not in res or "categories" not in res:
        raise KeyError(f"{path} is missing 'rdms' or 'categories'.")

    rdms = np.asarray(res["rdms"])
    cats = np.asarray(res["categories"])

    if window is not None:
        if "times" not in res:
            raise KeyError(f"{path} has no 'times' key; set WINDOW_MS = None.")
        times = np.asarray(res["times"])
        mask = (times >= window[0]) & (times <= window[1])
        if not mask.any():
            raise ValueError(f"No time bins in window {window} for {path}.")
        rdms = rdms[mask]

    peak = pd.Series(rdms.max(axis=0), index=cats)
    mean = pd.Series(rdms.mean(axis=0), index=cats)
    return peak, mean


def build_table(series_by_model):
    """Align all models to IT's category order. Raises on any mismatch
    (no silent dropna)."""
    ref = series_by_model["IT"].index
    for name, s in series_by_model.items():
        if not s.index.is_unique:
            raise ValueError(f"Duplicate categories in {name}.")
        if set(s.index) != set(ref) or len(s) != len(ref):
            missing = set(ref) - set(s.index)
            extra = set(s.index) - set(ref)
            raise ValueError(f"Category mismatch for {name}: "
                             f"missing {sorted(missing)[:5]}, extra {sorted(extra)[:5]}")
    table = pd.DataFrame({name: s.reindex(ref) for name, s in series_by_model.items()})
    return table.rename_axis("category")


# ---- Plots -----------------------------------------------------------------

def plot_bars(table, metric_label, title, out_path):
    cats = table.index.values
    x = np.arange(len(cats))
    w = 0.27
    fig, ax = plt.subplots(figsize=(22, 8))
    for i, m in enumerate(MODELS):
        ax.bar(x + (i - 1) * w, table[m], w, label=m, color=COLORS[m], zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=90, fontsize=8)
    ax.set_xlim(-0.6, len(cats) - 0.4)
    ax.set_ylim(0, table.max().max() * 1.08)
    ax.set_xlabel("Semantic category", fontsize=12)
    ax.set_ylabel(f"{metric_label} recall", fontsize=13)
    ax.set_title(title, fontsize=15, pad=15)
    ax.grid(axis="y", linestyle="--", alpha=0.6, zorder=1)
    ax.legend(fontsize=11, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_path}")

from matplotlib.patches import Patch


POINT_COLOR = "#333333"  # one color for all points; change here if you want another


POINT_COLOR = "black"  # one color for every point


def plot_scatter(table, metric_label, title, out_path):
    """Three pairwise panels on a shared axis range. All points share one color.
    Points above the diagonal: the y-axis model has higher recall."""
    pairs = [
        ("V4", "IT"),            # x = V4, y = IT
        ("Joint V4+IT", "IT"),   # x = IT, y = Joint
        ( "Joint V4+IT", "V4"),   # x = V4, y = Joint
    ]

    lo = table[MODELS].min().min() - 0.02
    hi = table[MODELS].max().max() + 0.02

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    for ax, (xm, ym) in zip(axes, pairs):
        x = table[xm].values
        y = table[ym].values

        ax.scatter(x, y, alpha=0.6, s=60, color=POINT_COLOR,
                   edgecolor="k", linewidth=0.3, zorder=2)
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5, zorder=3)

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")

        n_y_higher = int((y > x).sum())
        n_x_higher = int((y < x).sum())
        ax.text(0.97, 0.03,
                f"{ym} higher: {n_y_higher}\n{xm} higher: {n_x_higher}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

        ax.set_xlabel(f"{metric_label} recall: {xm}", fontsize=11, color="black")
        ax.set_ylabel(f"{metric_label} recall: {ym}", fontsize=11, color="black")
        ax.set_title(f"{ym} vs {xm}", fontsize=12, fontweight="bold", color="black")
        ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


# ---- Summary ---------------------------------------------------------------

def print_summary(table, metric_label):
    best = table.idxmax(axis=1).value_counts().reindex(MODELS, fill_value=0)
    print(f"\n=== {metric_label} recall: {len(table)} categories ===")
    print(table.mean().round(3).to_string())
    print("Categories where each model is best:")
    print(best.to_string())


# ---- Main ------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    if len(set(RESULTS.values())) != len(RESULTS):
        raise ValueError("Two models point to the same results.pkl.")

    peaks, means = {}, {}
    for name, path in RESULTS.items():
        print(f"Loading {name}: {path}")
        peaks[name], means[name] = load_recall(path, WINDOW_MS)


    for metric_label, series in [("Peak", peaks), ("Mean", means)]:
        table = build_table(series)
        key = metric_label.lower()
        print_summary(table, metric_label)

        table.to_csv(os.path.join(OUT_DIR, f"{key}_recall_IT_V4_joint_v4it.csv"))
        plot_bars(table, metric_label,
                  f"{metric_label} category recall: IT vs V4 vs Joint V4+IT",
                  os.path.join(OUT_DIR, f"{key}_category_comparison_IT_V4_joint_v4it.png"))
        plot_scatter(table, metric_label,
                     f"{metric_label} category recall: pairwise comparison",
                     os.path.join(OUT_DIR, f"{key}_category_scatter_IT_V4_joint_v4it.png"))

    v4_better = table.index[table["V4"] > table["IT"]]
    print(len(v4_better), list(v4_better))

    v4_better = table.index[table["V4"] > table["Joint V4+IT"]]
    print(len(v4_better), list(v4_better))


if __name__ == "__main__":
    main()