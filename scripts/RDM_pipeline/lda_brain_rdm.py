#!/usr/bin/env python
"""
lda_brain_rdm.py
----------------
Readout-space comparison of brain and GRU category geometry.

For each held-out fold and each time bin:
  - raw brain RDM:  correlation distance between category-averaged test patterns
  - LDA brain RDM:  LDA fitted on TRAINING trials only, test trials projected,
                    then the same category-averaged correlation distance
  - LDA null (opt): same as LDA, but training labels permuted within the
                    training split before fitting

Each RDM is averaged over folds. The GRU RDM (fold-averaged, test trials only)
is compared to each brain RDM per time bin with Spearman correlation over the
upper triangle. Raw and LDA brain RDMs use the same test trials and the same
resampling seeds, so the comparison is matched.

Usage:
    python lda_brain_rdm.py \
        --run-dir /share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_IT \
        --gru-rdm /share/klab/danthes/rdaubert/GRU/results/rdms/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_IT_GRU_averaged_rdms.pkl \
        --output-dir /share/klab/danthes/rdaubert/GRU/results/lda_brain_rdm/IT \
        --null

Dry run (first 3 time bins only):
    python lda_brain_rdm.py ... --max-times 3
"""

import argparse
import os
import pickle as pkl
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRU_ROOT = "/share/klab/danthes/rdaubert/GRU"
sys.path.insert(0, f"{GRU_ROOT}/scripts")
from macaquethings.data_util.load_data import load_data
from macaquethings.data_util.process_data import process_data


# ================================================================== args
def parse_args():
    p = argparse.ArgumentParser(description="LDA-projected vs raw brain RDMs compared with GRU RDMs")
    p.add_argument("--run-dir", required=True, help="rnn_decoding run dir containing results.pkl")
    p.add_argument("--gru-rdm", required=True, help="fold-averaged GRU RDM pkl")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--navg", type=int, default=10, help="trials per category per sample")
    p.add_argument("--n-samples", type=int, default=200, help="resampling draws per RDM")
    p.add_argument("--shrinkage", default="auto", help="LDA shrinkage ('auto' or float)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--null", action="store_true", help="also run the label-shuffled LDA null")
    p.add_argument("--max-times", type=int, default=None, help="use only the first N time bins (testing)")
    return p.parse_args()


# ================================================================== RDM helpers
def category_rdm(Z, y_vec, categories, navg, n_samples, rng):
    """Z: [trials, dims] for one time bin. Returns mean category RDM [C, C]."""
    idx = {c: np.where(y_vec == c)[0] for c in categories}
    n_cats = len(categories)
    acc = np.zeros((n_cats, n_cats))
    for _ in range(n_samples):
        P = np.stack([Z[rng.choice(idx[c], size=navg, replace=False)].mean(axis=0)
                      for c in categories])
        acc += squareform(pdist(P, metric="correlation"))
    return acc / n_samples


def rdm_movie(X_seq, y, fold_splits, categories, args, mode):
    """
    mode: 'raw'  -> correlation RDM on raw test patterns
          'lda'  -> LDA fitted on training trials, applied to test trials
          'null' -> LDA fitted on training trials with labels shuffled within the split
    Returns [n_times, C, C], averaged over folds.
    """
    n_t, n_cats = X_seq.shape[1], len(categories)
    rdms = np.zeros((n_t, n_cats, n_cats))

    for f, (tr, te) in enumerate(fold_splits):
        y_tr = y[tr]
        y_te = y[te]
        navg = min(args.navg, min(np.sum(y_te == c) for c in categories))
        if mode == "null":
            rng_null = np.random.default_rng(args.seed + 7 + f)
            y_fit = rng_null.permutation(y_tr)
        else:
            y_fit = y_tr

        for t in range(n_t):
            if mode == "raw":
                Z_te = X_seq[te, t, :]
            else:
                lda = LDA(solver="eigen", shrinkage=args.shrinkage,
                          n_components=min(n_cats - 1, X_seq.shape[2]))
                lda.fit(X_seq[tr, t, :], y_fit)              # training trials only
                Z_te = lda.transform(X_seq[te, t, :])        # held-out trials

            # same seed for raw, lda and null, so resampled trials are matched
            rng = np.random.default_rng(args.seed + 1000 * f + t)
            rdms[t] += category_rdm(Z_te, y_te, categories, navg, args.n_samples, rng)

        print(f"  [{mode}] fold {f + 1}/{len(fold_splits)} done", flush=True)

    return rdms / len(fold_splits)


# ================================================================== comparison
def rdm_similarity(rdm_a, rdm_b, times_a, times_b, n_cats):
    """Spearman correlation of upper triangles at time points shared by both sources."""
    iu = np.triu_indices(n_cats, k=1)
    pairs = [(i, j) for i, ta in enumerate(times_a)
             for j, tb in enumerate(times_b) if np.isclose(ta, tb)]
    out_t, out_r = [], []
    for i, j in pairs:
        out_t.append(times_a[i])
        out_r.append(spearmanr(rdm_a[i][iu], rdm_b[j][iu]).correlation)
    return np.array(out_t), np.array(out_r)


def plot_similarity(curves, out_path, title):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, (t, r) in curves.items():
        ax.plot(t, r, lw=2, label=label)
    ax.axvline(0, color="k", ls="--", lw=0.8)
    ax.axhline(0, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("Spearman ρ with GRU RDM")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"saved plot: {out_path}")


# ================================================================== main
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- decoder results: data config, decoding times, fold splits, categories
    with open(os.path.join(args.run_dir, "results.pkl"), "rb") as f:
        res = pkl.load(f)
    data_cfg = res["data_cfg"]
    decode_cfg = res["decode_cfg"]
    fold_splits = res["fold_splits"]
    decoding_times = np.asarray(decode_cfg["decoding_times"], dtype=float)
    categories = np.asarray(res["categories"])
    if args.max_times is not None:
        decoding_times = decoding_times[:args.max_times]
    print(f"Folds: {len(fold_splits)} | time bins: {len(decoding_times)} | "
          f"categories: {len(categories)}")

    # ---- reload data exactly as the decoder and extract_gru_rdms.py did
    time, X, y, groups, im_number, sess_idx, info, data_strs, h5_handle = load_data(
        data_cfg, root=GRU_ROOT)
    X, groups = process_data(X, sess_idx, im_number, groups, data_cfg)

    mask = np.isin(time, decoding_times)
    X_seq = np.transpose(X[:, :, mask], (0, 2, 1))          # [trials, time, channels]
    y = np.asarray(y).astype(str)
    assert X_seq.shape[0] == len(y), "trial count mismatch between X and labels"
    missing = set(np.unique(y)) ^ set(categories)
    assert not missing, f"label/category mismatch: {list(missing)[:5]}"
    print(f"X_seq: {X_seq.shape}  (trials x time x channels)")

    # ---- brain RDMs
    print("\n=== raw brain RDM ===")
    raw_rdm = rdm_movie(X_seq, y, fold_splits, categories, args, mode="raw")
    print("\n=== LDA-projected brain RDM ===")
    lda_rdm = rdm_movie(X_seq, y, fold_splits, categories, args, mode="lda")
    null_rdm = None
    if args.null:
        print("\n=== LDA null (shuffled training labels) ===")
        null_rdm = rdm_movie(X_seq, y, fold_splits, categories, args, mode="null")

    # ---- GRU RDM, aligned to the same category order by name
    with open(args.gru_rdm, "rb") as f:
        g = pkl.load(f)
    g_rdms = np.asarray(g["rdms"])
    g_times = np.asarray(g["times"], dtype=float)
    g_cats = np.asarray(g["categories"])
    assert set(g_cats) == set(categories), "GRU and decoder categories differ"
    idx = [list(g_cats).index(c) for c in categories]
    g_rdms = g_rdms[:, idx][:, :, idx]

    # ---- similarity to GRU over shared time bins
    n_cats = len(categories)
    t_raw, r_raw = rdm_similarity(raw_rdm, g_rdms, decoding_times, g_times, n_cats)
    t_lda, r_lda = rdm_similarity(lda_rdm, g_rdms, decoding_times, g_times, n_cats)
    table = pd.DataFrame({"time_ms": t_raw, "rho_raw_brain_vs_gru": r_raw})
    table = table.merge(pd.DataFrame({"time_ms": t_lda, "rho_lda_brain_vs_gru": r_lda}),
                        on="time_ms", how="outer")
    curves = {"raw brain vs GRU": (t_raw, r_raw), "LDA brain vs GRU": (t_lda, r_lda)}

    if null_rdm is not None:
        t_null, r_null = rdm_similarity(null_rdm, g_rdms, decoding_times, g_times, n_cats)
        table = table.merge(pd.DataFrame({"time_ms": t_null, "rho_null_lda_vs_gru": r_null}),
                            on="time_ms", how="outer")
        curves["LDA null vs GRU"] = (t_null, r_null)

    table = table.sort_values("time_ms").reset_index(drop=True)
    table.to_csv(os.path.join(args.output_dir, "similarity_to_gru.csv"), index=False)

    # ---- save RDMs in the standard format
    with open(os.path.join(args.output_dir, "lda_brain_rdms.pkl"), "wb") as f:
        pkl.dump(dict(rdms=lda_rdm, times=decoding_times, categories=categories,
                      cfg=dict(mode="lda", shrinkage=args.shrinkage, navg=args.navg,
                               n_samples=args.n_samples, seed=args.seed,
                               run_dir=args.run_dir)), f)
    with open(os.path.join(args.output_dir, "raw_brain_rdms.pkl"), "wb") as f:
        pkl.dump(dict(rdms=raw_rdm, times=decoding_times, categories=categories,
                      cfg=dict(mode="raw", navg=args.navg, n_samples=args.n_samples,
                               seed=args.seed, run_dir=args.run_dir)), f)

    # ---- summary and plot
    print("\n=== summary (mean Spearman ρ over shared bins) ===")
    print(table.drop(columns=[]).mean(numeric_only=True).round(3).to_string())
    plot_similarity(curves, os.path.join(args.output_dir, "similarity_to_gru.png"),
                    title=f"Similarity to GRU RDM over time ({os.path.basename(args.run_dir)})")
    print(f"\nDone. Outputs in {args.output_dir}/")


if __name__ == "__main__":
    main()