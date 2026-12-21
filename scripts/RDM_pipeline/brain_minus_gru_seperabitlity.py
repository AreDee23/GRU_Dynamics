"""
brain_minus_gru_separability.py
-------------------------------
For each semantic group, compute the brain-minus-GRU difference in mean
normalized separability over time (-50 to 340 ms), with a paired bootstrap
over categories.

Method:
  1. Separability per category and time = mean correlation distance to all
     other categories; normalized by z-scoring across categories per time bin
     (same as run_all_category_emergence.py).
  2. Brain and GRU categories are matched by name. Each category contributes
     d_c(t) = brain_c(t) - gru_c(t)  (paired, because the same category is
     compared in both sources).
  3. For each group, bootstrap over its member categories (with replacement):
     the group difference is the mean of d_c(t) over the resampled members.
  4. 95% percentile CI per time bin. A window is reported as significant
     only where the CI excludes zero.
  5. As a robustness check, two-sided bootstrap p-values are corrected across
     time bins within each group with Benjamini-Hochberg FDR.

Positive values = brain more separable than GRU.

Caveats:
  - Bootstrap is over categories only. It does not capture trial-sampling
    noise in either RDM, nor the fact that GRU RDMs use test trials only.
  - Groups overlap in principle, but get_category_groups assigns one group
    per category, so groups here are non-overlapping.
  - Significance is pointwise per time bin, and windows are tested in a
    single pass over time. Treat isolated short windows as tentative.
"""

import os
import pickle as pkl

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semantic_groups import get_category_groups

# ================================================================== SETTINGS
BASE_DIR = "/share/klab/danthes/rdaubert/GRU"
BRAIN_PKL = f"{BASE_DIR}/results/rdms/IT_rdms_restandardized_1.pkl"
GRU_PKL = f"{BASE_DIR}/results/rdms/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_IT_GRU_averaged_rdms.pkl"
META_CSV = f"{BASE_DIR}/datasets/stimulus_information.csv"
OUTPUT_DIR = f"{BASE_DIR}/results/category_emergence_new"

T_MIN, T_MAX = -50, 340          # GRU axis ends at 340 ms
N_BOOT = 2000
ALPHA = 0.05
MIN_MEMBERS = 3                  # groups with fewer members are skipped
RNG = np.random.default_rng(42)

SORT_GROUP_ORDER = [
    "body_parts", "human_face", "mammal", "non_mammal",
    "inanimate_natural", "inanimate_manmade", "other",
]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================================================================== loading
def load_rdm(path):
    with open(path, "rb") as f:
        d = pkl.load(f)
    return (np.asarray(d["rdms"]),
            np.asarray(d["times"], dtype=float),
            np.asarray(d["categories"]))


def align_categories(rdms, cats, ref_cats):
    """Reorder a [T, C, C] RDM so its categories match ref_cats by name."""
    if set(cats) != set(ref_cats):
        only_a = set(cats) - set(ref_cats)
        only_b = set(ref_cats) - set(cats)
        raise ValueError(f"Category sets differ. Only in GRU: {list(only_a)[:5]}, "
                         f"only in brain: {list(only_b)[:5]}")
    idx = [list(cats).index(c) for c in ref_cats]
    return rdms[:, idx][:, :, idx]


def common_time_indices(brain_times, gru_times):
    """Indices of time bins inside [T_MIN, T_MAX] that exist in both sources."""
    bi, gi, t_out = [], [], []
    for i, t in enumerate(brain_times):
        if not (T_MIN <= t <= T_MAX):
            continue
        j = np.where(np.isclose(gru_times, t))[0]
        if len(j):
            bi.append(i)
            gi.append(j[0])
            t_out.append(t)
    return np.array(bi), np.array(gi), np.array(t_out)


# ================================================================== separability
def compute_separability(rdms):
    """[T, C, C] -> [T, C]: mean distance of each category to all others."""
    n_cats = rdms.shape[1]
    off = ~np.eye(n_cats, dtype=bool)
    sep = np.empty(rdms.shape[:2])
    for t in range(rdms.shape[0]):
        for c in range(n_cats):
            sep[t, c] = rdms[t, c][off[c]].mean()
    return sep


def normalize_across_categories(sep):
    """Z-score across categories at each time bin (as in run_all_category_emergence.py)."""
    mu = sep.mean(axis=1, keepdims=True)
    sd = sep.std(axis=1, keepdims=True)
    return (sep - mu) / (sd + 1e-12)


# ================================================================== statistics
def paired_group_bootstrap(d, rng, n_boot=N_BOOT):
    """d: [T, n] paired differences for the members of one group.
    Returns estimate, CI lo, CI hi, two-sided bootstrap p (per time bin)."""
    T, n = d.shape
    est = d.mean(axis=1)
    samp = rng.integers(0, n, size=(n_boot, n))          # resample categories
    boots = d[:, samp].mean(axis=2)                      # [T, n_boot]
    lo, hi = np.percentile(boots, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)], axis=1)
    p_lo = np.mean(boots <= 0, axis=1)
    p_hi = np.mean(boots >= 0, axis=1)
    p = np.clip(2 * np.minimum(p_lo, p_hi), 1.0 / n_boot, 1.0)
    return est, lo, hi, p


def bh_fdr(p, alpha=ALPHA):
    """Benjamini-Hochberg rejection mask."""
    p = np.asarray(p)
    n = len(p)
    order = np.argsort(p)
    passed = p[order] <= alpha * np.arange(1, n + 1) / n
    reject = np.zeros(n, dtype=bool)
    if passed.any():
        k = np.max(np.where(passed)[0])
        reject[order[:k + 1]] = True
    return reject


def contiguous_windows(times, mask):
    """List of (start_ms, end_ms, sign) for runs where mask is True."""
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if (not m or i == len(mask) - 1) and start is not None:
            end = i if m else i - 1
            runs.append((times[start], times[end]))
            start = None
    return runs


# ================================================================== plotting
def plot_group_differences(results, times, out_path):
    n = len(results)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.2 * nrows), squeeze=False)

    for ax, (g, r) in zip(axes.flat, results.items()):
        ylim = 1.1 * np.nanmax(np.abs(np.concatenate([r["lo"], r["hi"]])))
        ax.fill_between(times, r["lo"], r["hi"], color="gray", alpha=0.3, label="95% CI")
        ax.plot(times, r["est"], color="k", lw=1.8, label="brain − GRU")
        ax.fill_between(times, -ylim, ylim, where=r["sig"], color="orange",
                        alpha=0.25, label="CI excludes 0")
        ax.axhline(0, color="gray", lw=0.8, ls=":")
        ax.axvline(0, color="gray", lw=0.8, ls="--")
        ax.set_ylim(-ylim, ylim)
        ax.set_title(f"{g} (n={r['n']})", fontsize=10)
        ax.set_xlabel("time (ms)", fontsize=8)
        ax.set_ylabel("separability difference", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)

    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Brain − GRU normalized separability by semantic group (IT)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved plot: {out_path}")


# ================================================================== main
def main():
    META = pd.read_csv(META_CSV)

    b_rdms, b_times, b_cats = load_rdm(BRAIN_PKL)
    g_rdms, g_times, g_cats = load_rdm(GRU_PKL)
    g_rdms = align_categories(g_rdms, g_cats, b_cats)
    categories = b_cats

    bi, gi, times = common_time_indices(b_times, g_times)
    if len(times) == 0:
        raise ValueError("No shared time bins in the -50 to 340 ms window.")
    print(f"Common window: {times[0]:.0f} to {times[-1]:.0f} ms ({len(times)} bins)")

    sep_b = normalize_across_categories(compute_separability(b_rdms[bi]))
    sep_g = normalize_across_categories(compute_separability(g_rdms[gi]))

    groups = np.asarray(get_category_groups(META, categories))
    group_list = [g for g in SORT_GROUP_ORDER if g in set(groups)]
    group_list += sorted(set(groups) - set(SORT_GROUP_ORDER))

    results, rows, summary = {}, [], []
    for g in group_list:
        members = np.where(groups == g)[0]
        if len(members) < MIN_MEMBERS:
            print(f"skip {g}: only {len(members)} members")
            continue

        d = sep_b[:, members] - sep_g[:, members]        # paired by category
        est, lo, hi, p = paired_group_bootstrap(d, RNG)
        sig_ci = (lo > 0) | (hi < 0)
        sig_fdr = bh_fdr(p)

        results[g] = dict(n=len(members), est=est, lo=lo, hi=hi, sig=sig_ci)

        for i, t in enumerate(times):
            rows.append(dict(group=g, n_members=len(members), time_ms=t,
                             diff=est[i], ci_lo=lo[i], ci_hi=hi[i],
                             p_boot=p[i], sig_ci=bool(sig_ci[i]),
                             sig_fdr=bool(sig_fdr[i])))

        for kind, mask in [("CI excludes 0", sig_ci), ("FDR-corrected", sig_fdr)]:
            for s, e in contiguous_windows(times, mask):
                i0 = np.where(times == s)[0][0]
                i1 = np.where(times == e)[0][0]
                direction = "brain > GRU" if est[i0:i1 + 1].mean() > 0 else "brain < GRU"
                summary.append(dict(group=g, criterion=kind,
                                    start_ms=s, end_ms=e, direction=direction))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "brain_minus_gru_by_group.csv"), index=False)

    sdf = pd.DataFrame(summary)
    sdf.to_csv(os.path.join(OUTPUT_DIR, "significant_windows.csv"), index=False)

    print("\nSignificant windows (CI excludes 0):")
    print(sdf[sdf["criterion"] == "CI excludes 0"].to_string(index=False)
          if len(sdf) else "  none")
    print("\nSignificant windows (BH-FDR across time, per group):")
    print(sdf[sdf["criterion"] == "FDR-corrected"].to_string(index=False)
          if len(sdf) else "  none")

    if results:
        plot_group_differences(results, times,
                               os.path.join(OUTPUT_DIR, "brain_minus_gru_by_group.png"))
    print(f"\nDone. Outputs in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()