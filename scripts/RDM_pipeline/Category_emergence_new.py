"""
run_all_category_emergence.py  (revised)
----------------------------------------
Category-emergence analysis across all available RDM sources (brain V1/V4/IT
and GRU hidden-state RDMs per ROI).

Per category:
  - separability = mean correlation distance to all other categories
  - normalized separability = z-score across categories at each timepoint
  - baseline = mean normalized separability for t < 0 (pre-stimulus)
  - onset search is restricted to t >= 0
  - onset = first post-stimulus time where the curve reaches
    baseline + pct/100 * (peak - baseline), with peak taken from t >= 0
  - categories are flagged (not ranked) if the curve has no rise above
    baseline, or is already above threshold at the first post-stimulus bin

Per source:
  - bootstrap CI for the median onset over categories
  - onset summaries for thresholds 50, 75, 90 % (robustness)

Heatmaps use FIXED, data-independent row orders (never the onset sort):
  - semantic order: group (from stimulus metadata), then alphabetical
  - alphabetical order: neutral control

Usage:
    python run_all_category_emergence.py
"""

import os
import glob
import pickle as pkl
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semantic_groups import get_category_groups

# ================================================================== SETTINGS
# ================================================================== SETTINGS
BASE_DIR = "/share/klab/danthes/rdaubert/GRU"
RDM_DIR = f"{BASE_DIR}/results/rdms"
OUTPUT_DIR = f"{BASE_DIR}/results/category_emergence_new"
META_CSV = f"{BASE_DIR}/datasets/stimulus_information.csv"

assert OUTPUT_DIR.startswith(BASE_DIR + "/"), f"OUTPUT_DIR looks wrong: {OUTPUT_DIR}"
print("Reading RDMs from:", RDM_DIR, flush=True)
print("Writing to:", OUTPUT_DIR, flush=True)

MAIN_THRESHOLD = 75                 # threshold used for the main ranking
ROBUSTNESS_THRESHOLDS = (50, 75, 90)
TOP_N = 10
N_BOOT = 2000
RNG = np.random.default_rng(42)

# Same group hierarchy as rdm_movie.py. Keep the two in sync.
SORT_GROUP_ORDER = [
    "body_parts", "human_face", "mammal", "non_mammal",
    "inanimate_natural", "inanimate_manmade", "other",
]

os.makedirs(OUTPUT_DIR, exist_ok=True)
META = pd.read_csv(META_CSV)

BRAIN_SOURCES = {
    "V1_brain": f"{RDM_DIR}/V1_rdms_restandardized_1.pkl",
    "V4_brain": f"{RDM_DIR}/V4_rdms_restandardized_1.pkl",
    "IT_brain": f"{RDM_DIR}/IT_rdms_restandardized_1.pkl",
}

GRU_ROI_RUN_NAMES = {
    "V1_gru": f"{RDM_DIR}/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_V1_GRU_averaged_rdms.pkl",
    "V4_gru": f"{RDM_DIR}/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_V4_GRU_averaged_rdms.pkl",
    "IT_gru": f"{RDM_DIR}/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_IT_GRU_averaged_rdms.pkl",
}

# ================================================================== row orders
def semantic_order(categories):
    """Fixed, data-independent order: semantic group, then alphabetical within group."""
    groups = np.asarray(get_category_groups(META, categories))
    sort_key = {g: i for i, g in enumerate(SORT_GROUP_ORDER)}
    order = sorted(range(len(categories)),
                   key=lambda i: (sort_key.get(groups[i], 99), categories[i]))
    return np.array(order), groups


def alphabetical_order(categories):
    """Neutral control order. Does not depend on the data."""
    return np.argsort(categories)


# ================================================================== GRU averaging
def find_or_build_gru_averaged_rdm(source):
    """Return a path to a fold-averaged GRU RDM pkl.

    `source` is either an existing file path (used as-is) or a run name, in
    which case the averaged file is looked up in RDM_DIR, or built from the
    per-fold files if they exist. Returns None if nothing usable is found.
    """
    if os.path.isfile(source):
        print(f"  using averaged file: {source}")
        return source

    run_name = source
    averaged_path = f"{RDM_DIR}/{run_name}_GRU_averaged_rdms.pkl"
    if os.path.exists(averaged_path):
        print(f"  found existing averaged file: {averaged_path}")
        return averaged_path

    fold_paths = sorted(glob.glob(f"{RDM_DIR}/{run_name}_GRU_hidden_fold*_rdms.pkl"))
    if not fold_paths:
        print(f"  no averaged or per-fold files for '{run_name}' -- skipping")
        return None
    if len(fold_paths) < 5:
        print(f"  WARNING: only {len(fold_paths)}/5 fold files for '{run_name}'")

    folds = []
    for fp in fold_paths:
        with open(fp, "rb") as f:
            folds.append(pkl.load(f))

    ref_times, ref_cats = folds[0]["times"], folds[0]["categories"]
    for fr, fp in zip(folds[1:], fold_paths[1:]):
        if not np.allclose(fr["times"], ref_times):
            raise ValueError(f"Time axis mismatch in {fp}")
        if not np.array_equal(fr["categories"], ref_cats):
            raise ValueError(f"Category order mismatch in {fp}")

    out = dict(
        rdms=np.mean([fr["rdms"] for fr in folds], axis=0),
        rdms_std=np.mean([fr["rdms_std"] for fr in folds], axis=0),
        times=ref_times,
        categories=ref_cats,
        cfg=dict(run_name=run_name, source="GRU_hidden_state_averaged",
                 n_folds_averaged=len(folds),
                 fold_files=[os.path.basename(p) for p in fold_paths]),
    )
    with open(averaged_path, "wb") as f:
        pkl.dump(out, f)
    print(f"  saved averaged file: {averaged_path}")
    return averaged_path


# ================================================================== core metrics
def compute_separability(rdms):
    """rdms: [T, C, C]. Mean dissimilarity of each category to all others."""
    n_cats = rdms.shape[1]
    off = ~np.eye(n_cats, dtype=bool)
    sep = np.empty(rdms.shape[:2])
    for t in range(rdms.shape[0]):
        for c in range(n_cats):
            sep[t, c] = rdms[t, c][off[c]].mean()
    return sep


def normalize_across_categories(sep):
    """Z-score across categories at each timepoint (removes shared global trend)."""
    mu = sep.mean(axis=1, keepdims=True)
    sd = sep.std(axis=1, keepdims=True)
    return (sep - mu) / (sd + 1e-12)


def onset_for_curve(curve, times, pct):
    """Onset search restricted to t >= 0. Returns a dict with onset (NaN if
    not defined) and a status string explaining why."""
    pre = times < 0
    post = ~pre

    base = curve[pre].mean()
    pc, pt = curve[post], times[post]
    pk_i = int(np.argmax(pc))
    pk, pk_t = pc[pk_i], pt[pk_i]
    thr = base + pct / 100.0 * (pk - base)

    out = dict(
        baseline=base, peak=pk, peak_time_ms=pk_t, threshold=thr,
        pre_max=curve[pre].max() if pre.any() else np.nan,
        pre_stim_above_threshold=bool(curve[pre].max() >= thr) if pre.any() else False,
        onset_ms=np.nan, status="ok",
    )

    if pk <= base:
        out["status"] = "no_rise_above_baseline"
        return out
    if pc[0] >= thr:
        # already at threshold at the first post-stimulus bin: the rise is not observed
        out["status"] = "high_at_window_start"
        return out

    out["onset_ms"] = pt[int(np.argmax(pc >= thr))]
    return out


def bootstrap_median_ci(values, n_boot=N_BOOT):
    v = values[~np.isnan(values)]
    if len(v) < 5:
        return np.nan, np.nan, np.nan
    boots = RNG.choice(v, size=(n_boot, len(v)), replace=True)
    med = np.median(boots, axis=1)
    return float(np.median(v)), float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


# ================================================================== plotting
def plot_heatmap(sep_norm, times, categories, order, title, out_path, groups=None):
    """Heatmap with rows in a fixed, data-independent order.

    If `groups` (per-category group labels) is given, white lines mark group
    boundaries. Pass it only for the semantic order, where boundaries make sense.
    """
    mask = times <= 350
    sep_norm = sep_norm[mask, :]  # Filter time axis (rows)
    times = times[mask]  # Filter time axis (extent)
    # ----------------------------


    n_cats = len(categories)
    vmax = np.percentile(np.abs(sep_norm), 99)

    fig, ax = plt.subplots(figsize=(10, 12))
    im = ax.imshow(sep_norm[:, order].T, aspect="auto", cmap="RdBu_r",
                   extent=[times[0], times[-1], n_cats, 0],
                   vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.axvline(0, color="k", lw=1, ls="--")

    if groups is not None:
        g_sorted = np.asarray(groups)[order]
        for i in range(1, n_cats):
            if g_sorted[i] != g_sorted[i - 1]:
                ax.axhline(i, color="white", lw=1.2)

    ax.set_yticks(np.arange(n_cats) + 0.5)
    ax.set_yticklabels(categories[order], fontsize=5)
    ax.set_xlabel("time (ms)")
    ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax, label="separability, z-scored across categories", shrink=0.6)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved heatmap: {out_path}")


def group_order_for(groups):
    """Fixed group order: SORT_GROUP_ORDER first, then any other groups alphabetically."""
    present = sorted(set(groups))
    ordered = [g for g in SORT_GROUP_ORDER if g in present]
    return ordered + [g for g in present if g not in SORT_GROUP_ORDER]


def group_stats(sep_norm, categories, groups):
    """Per group: mean and SEM over member categories at each timepoint."""
    out = {}
    for g in group_order_for(groups):
        idx = np.where(np.asarray(groups) == g)[0]
        sub = sep_norm[:, idx]
        mean = sub.mean(axis=1)
        if len(idx) > 1:
            sem = sub.std(axis=1, ddof=1) / np.sqrt(len(idx))
        else:
            sem = np.zeros_like(mean)
        out[g] = dict(mean=mean, sem=sem, n=len(idx),
                      members=list(categories[idx]))
    return out


def plot_group_heatmap(stats, times, name, out_path):
    """Group x time heatmap of mean normalized separability, fixed group order."""
    labels = [f"{g} (n={v['n']})" for g, v in stats.items()]
    M = np.array([v["mean"] for v in stats.values()])
    vmax = np.percentile(np.abs(M), 99)

    fig, ax = plt.subplots(figsize=(10, 0.5 * len(labels) + 2))
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r",
                   extent=[times[0], times[-1], len(labels), 0],
                   vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.axvline(0, color="k", lw=1, ls="--")
    ax.set_yticks(np.arange(len(labels)) + 0.5)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("time (ms)")
    ax.set_title(f"{name}: group mean separability (fixed group order)", fontsize=10)
    plt.colorbar(im, ax=ax, label="mean normalized separability", shrink=0.8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved group heatmap: {out_path}")


def plot_group_curves(stats, times, name, out_path):
    """One line per group with a SEM band across member categories."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for g, v in stats.items():
        ax.plot(times, v["mean"], label=f"{g} (n={v['n']})", lw=2)
        ax.fill_between(times, v["mean"] - v["sem"], v["mean"] + v["sem"], alpha=0.15)
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.axhline(0, color="gray", lw=0.6, ls=":")
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("mean normalized separability")
    ax.set_title(f"{name}: group separability over time (band = SEM across members)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved group curves: {out_path}")


def save_group_csv(stats, times, name, out_path):
    """Long-format table: group, time, mean, sem, n."""
    rows = []
    for g, v in stats.items():
        for t, m, s in zip(times, v["mean"], v["sem"]):
            rows.append(dict(group=g, time_ms=t, mean=m, sem=s, n_members=v["n"]))
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"  saved group table: {out_path}")


# ================================================================== per-source analysis
def run_category_emergence(rdm_path, name):
    print(f"\n{'=' * 70}\nCATEGORY EMERGENCE: {name}\n  source: {rdm_path}\n{'=' * 70}")

    with open(rdm_path, "rb") as f:
        d = pkl.load(f)

    rdms = np.asarray(d["rdms"])
    times = np.asarray(d["times"], dtype=float)
    categories = np.asarray(d["categories"])
    n_times, n_cats, _ = rdms.shape

    steps = np.diff(times)
    print(f"  shape {rdms.shape}, time {times[0]:.0f} to {times[-1]:.0f} ms, "
          f"step {steps.min():.1f}-{steps.max():.1f} ms")
    if not np.allclose(steps, 10, atol=1e-6):
        print("  WARNING: time axis is not uniformly 10 ms -- check the source.")
    if not np.any(times < 0) or not np.any(times >= 0):
        raise ValueError(f"{name}: time axis must include both pre- and post-stimulus bins")

    sep = compute_separability(rdms)
    sep_norm = normalize_across_categories(sep)

    # ---------------------------------------------------- per-category onsets
    per_thr = {}
    for pct in ROBUSTNESS_THRESHOLDS:
        rows = []
        for c, cat in enumerate(categories):
            r = onset_for_curve(sep_norm[:, c], times, pct)
            r["category"] = cat
            rows.append(r)
        per_thr[pct] = pd.DataFrame(rows)

    for pct, dfp in per_thr.items():
        dfp.to_csv(os.path.join(OUTPUT_DIR, f"{name}_category_emergence_p{pct}.csv"), index=False)

    df = per_thr[MAIN_THRESHOLD].copy()
    df = df.sort_values(["status", "onset_ms"], key=lambda s: s.map(
        {"ok": 0}).fillna(1) if s.name == "status" else s)

    # ---------------------------------------------------- summary
    summary = []
    for pct in ROBUSTNESS_THRESHOLDS:
        dfp = per_thr[pct]
        valid = dfp["onset_ms"].values.astype(float)
        med, lo, hi = bootstrap_median_ci(valid)
        summary.append(dict(
            source=name, threshold_pct=pct,
            n_categories=n_cats,
            n_valid_onset=int(np.sum(~np.isnan(valid))),
            n_no_rise=int((dfp["status"] == "no_rise_above_baseline").sum()),
            n_high_at_start=int((dfp["status"] == "high_at_window_start").sum()),
            n_pre_stim_above_thr=int(dfp["pre_stim_above_threshold"].sum()),
            median_onset_ms=med, ci95_low_ms=lo, ci95_high_ms=hi,
        ))
    summary_df = pd.DataFrame(summary)
    print(summary_df.to_string(index=False))

    csv_path = os.path.join(OUTPUT_DIR, f"{name}_category_emergence.csv")
    df.to_csv(csv_path, index=False)
    summary_df.to_csv(os.path.join(OUTPUT_DIR, f"{name}_onset_summary.csv"), index=False)
    print(f"  saved table: {csv_path}")

    # ---------------------------------------------------- line plot (valid onsets only)
    ok = df[df["status"] == "ok"].sort_values("onset_ms")
    fastest, slowest = ok.head(TOP_N), ok.tail(TOP_N)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, sub, title in [(axes[0], fastest, f"Fastest valid onsets (top {TOP_N})"),
                           (axes[1], slowest, f"Slowest valid onsets (bottom {TOP_N})")]:
        for _, row in sub.iterrows():
            c = np.where(categories == row["category"])[0][0]
            ax.plot(times, sep_norm[:, c], label=row["category"], alpha=0.8)
        ax.axvline(0, color="k", lw=0.8, ls="--")
        ax.axhline(0, color="gray", lw=0.6, ls=":")
        ax.set_title(title)
        ax.set_xlabel("time (ms)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("separability, z-scored across categories")
    fig.suptitle(f"{name}: per-category emergence ({MAIN_THRESHOLD}% threshold)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, f"{name}_category_emergence.png")
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------- heatmaps (fixed orders, never onset-sorted)
    sem_ord, groups = semantic_order(categories)
    alp_ord = alphabetical_order(categories)

    plot_heatmap(sep_norm, times, categories, sem_ord,
                 f"{name}: normalized separability (semantic group order)",
                 os.path.join(OUTPUT_DIR, f"{name}_heatmap_semantic.png"),
                 groups=groups)

    plot_heatmap(sep_norm, times, categories, alp_ord,
                 f"{name}: normalized separability (alphabetical control)",
                 os.path.join(OUTPUT_DIR, f"{name}_heatmap_alphabetical.png"))

    stats = group_stats(sep_norm, categories, groups)
    plot_group_heatmap(stats, times, name,
                       os.path.join(OUTPUT_DIR, f"{name}_group_heatmap.png"))
    plot_group_curves(stats, times, name,
                      os.path.join(OUTPUT_DIR, f"{name}_group_curves.png"))
    save_group_csv(stats, times, name,
                   os.path.join(OUTPUT_DIR, f"{name}_group_curves.csv"))

    print(f"  saved plots for {name}")
    return df, summary_df




# ================================================================== run all
if __name__ == "__main__":
    all_summaries = []

    print("#" * 70 + "\nBRAIN RDM SOURCES\n" + "#" * 70)
    sources = []
    for name, path in BRAIN_SOURCES.items():
        if os.path.exists(path):
            sources.append((name, path))
        else:
            print(f"SKIP {name}: {path} not found")

    print("\n" + "#" * 70 + "\nGRU RDM SOURCES\n" + "#" * 70)
    for name, source in GRU_ROI_RUN_NAMES.items():
        print(f"\n--- {name} ---")
        gru_path = find_or_build_gru_averaged_rdm(source)
        if gru_path is not None:
            sources.append((name, gru_path))

    for name, path in sources:
        _, summ = run_category_emergence(path, name)
        all_summaries.append(summ)

    if all_summaries:
        combined = pd.concat(all_summaries, ignore_index=True)
        combined.to_csv(os.path.join(OUTPUT_DIR, "all_sources_onset_summary.csv"), index=False)
        print("\nCombined summary saved to all_sources_onset_summary.csv")
        print(combined.to_string(index=False))



    print("\nDONE.")

import pandas as pd
from scipy.stats import spearmanr

RES = "/share/klab/danthes/rdaubert/GRU/results/category_emergence_new"
for src in ["V1_brain", "V4_brain", "IT_brain", "V1_gru", "V4_gru", "IT_gru"]:
    t = {p: pd.read_csv(f"{RES}/{src}_category_emergence_p{p}.csv") for p in (50, 75, 90)}
    m = t[50][["category", "onset_ms", "peak_time_ms"]].rename(columns={"onset_ms": "o50", "peak_time_ms": "pk50"})
    for p in (75, 90):
        m = m.merge(t[p][["category", "onset_ms", "peak_time_ms"]].rename(
            columns={"onset_ms": f"o{p}", "peak_time_ms": f"pk{p}"}), on="category")
    flagged = (m["o75"] == 10) | (m["o75"] == m["pk75"]) | (m["pk75"] >= 320)
    ok = m.dropna(subset=["o75"])
    rho = spearmanr(m.dropna(subset=["o50", "o75"])["o50"], m.dropna(subset=["o50", "o75"])["o75"]).correlation
    print(f"{src}: median75 all={ok['o75'].median()}, "
          f"excl. flagged={ok.loc[~flagged[ok.index], 'o75'].median()}, "
          f"n_flagged={int(flagged.sum())}, rho50-75={rho:.2f}")
    m.to_csv(f"{RES}/{src}_robustness.csv", index=False)