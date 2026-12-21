"""
diagnostics.py

Checks whether category structure before stimulus onset comes from the
GRU input pipeline (process_data) rather than from the model.

Run make_trials_npz.py first.

  Step 1: category x session crosstab (confound check)
  Step 2: normalization statistics, full window vs pre-onset only (leak check)
  Step 3: category RDM from input at -50 ms (pre) and +150 ms (positive control),
          for raw, brain-style, and GRU-processed input, with a
          label-permutation test on the semantic model R^2.

Note: brain_style here skips the 10 ms binning from compute_rdms.py.
"""

import pickle

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.spatial.distance import pdist, squareform
from scipy.stats import chi2_contingency

# ============================== CONFIG ==============================
TRIALS_NPZ = "/share/klab/danthes/rdaubert/GRU/results/diagnostics/trials_input.npz"
META_CSV = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"

MODEL_DIMS = [
    "animate", "human_face", "human", "mammal", "non_mammal", "body_parts",
    "natural", "artificial", "food", "tools", "vehicles", "furniture",
]
PRE_T = -50      # ms
POST_T = 150     # ms, positive control
N_PERM = 1000
SEED = 0
EPS = 1e-8


# ============================== LOADING ==============================
def load_trials():
    """Returns conditions (name -> [trials, time, channels]), times, labels, sessions, cats."""
    d = np.load(TRIALS_NPZ, allow_pickle=True)
    conditions = {
        "raw": d["X_raw"].astype(float),
        "gru_processed": d["X_gru"].astype(float),
    }
    times = d["times"].astype(float)
    labels = d["labels"].astype(str)
    sessions = d["sessions"]
    cats = [str(c) for c in d["cats"]]
    return conditions, times, labels, sessions, cats


# ============================== MODEL RDMs ==============================
def build_model_stack(cats):
    meta = pd.read_csv(META_CSV)
    first = meta.groupby("category").first()
    missing = set(cats) - set(first.index)
    assert not missing, f"categories missing from metadata: {list(missing)[:5]}"

    stack, names = [], []
    for dim in MODEL_DIMS:
        if dim not in first.columns:
            print(f"  skip {dim}: not in metadata")
            continue
        v = first.loc[cats, dim].values
        rdm = (v[:, None] != v[None, :]).astype(float)
        if rdm.std() == 0:
            print(f"  skip {dim}: no variance")
            continue
        stack.append(rdm)
        names.append(dim)
    return np.array(stack), names


# ============================== R^2 AND PERMUTATION ==============================
def _ut(M):
    return M[np.triu_indices(M.shape[0], k=1)]


def semantic_r2(rdm, model_stack):
    """NNLS fit of a z-scored RDM (upper triangle) on z-scored model RDMs."""
    y = _ut(rdm)
    y = (y - y.mean()) / (y.std() + EPS)
    X = np.column_stack([_ut(m) for m in model_stack])
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + EPS)
    w, _ = nnls(X, y)
    ss_res = np.sum((y - X @ w) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def perm_test(rdm, model_stack, n_perm=N_PERM, seed=SEED):
    """Shuffle category labels (rows and columns of the RDM together)."""
    rng = np.random.default_rng(seed)
    r2_obs = semantic_r2(rdm, model_stack)
    count = 0
    for _ in range(n_perm):
        p = rng.permutation(rdm.shape[0])
        count += semantic_r2(rdm[np.ix_(p, p)], model_stack) >= r2_obs
    return r2_obs, (count + 1) / (n_perm + 1)


def category_rdm(F, labels, cats):
    """F: [trials, channels] at one timepoint. Correlation distance between category means."""
    means = np.stack([F[labels == c].mean(axis=0) for c in cats])
    return squareform(pdist(means, metric="correlation"))


# ============================== NORMALIZATION ==============================
def brain_style_zscore(X, sessions):
    """
    X: [trials, time, channels].
    Per channel per session z-score over trials (at each timepoint),
    then z-score pooled across sessions over trials (at each timepoint).
    Matches compute_rdms.py except for the 10 ms binning.
    """
    Xs = np.empty_like(X, dtype=float)
    for s in np.unique(sessions):
        idx = sessions == s
        mu = X[idx].mean(axis=0, keepdims=True)
        sd = X[idx].std(axis=0, keepdims=True) + EPS
        Xs[idx] = (X[idx] - mu) / sd
    mu = Xs.mean(axis=0, keepdims=True)
    sd = Xs.std(axis=0, keepdims=True) + EPS
    return (Xs - mu) / sd


# ============================== STEPS ==============================
def step1_category_session(labels, sessions):
    print("\n== Step 1: category x session ==")
    ct = pd.crosstab(labels, sessions)
    print(ct.to_string())
    print("\nSessions per category:")
    print((ct > 0).sum(axis=1).value_counts().sort_index().to_string())
    chi2, p, dof, expected = chi2_contingency(ct.values)
    print(f"\nchi2={chi2:.1f}, dof={dof}, p={p:.3g}, min expected={expected.min():.2f}")
    if expected.min() < 5:
        print("  note: small expected counts, treat p as approximate")


def step2_norm_dependence(X, times):
    print("\n== Step 2: normalization stats, full window vs pre-onset only ==")
    full = np.ones(len(times), dtype=bool)
    pre = times <= 0
    mu_f = X[:, full].mean(axis=(0, 1))
    sd_f = X[:, full].std(axis=(0, 1)) + EPS
    mu_p = X[:, pre].mean(axis=(0, 1))
    sd_p = X[:, pre].std(axis=(0, 1)) + EPS
    print(f"max |mu_full - mu_pre| / sd_full : {np.max(np.abs(mu_f - mu_p) / sd_f):.4f}")
    print(f"max |sd_full / sd_pre - 1|       : {np.max(np.abs(sd_f / sd_p - 1)):.4f}")
    print("  values far from 0 mean the raw input's statistics depend on the window")


def step3_input_test(conditions, times, labels, sessions, cats, model_stack):
    print("\n== Step 3: category RDM from input, label-permutation test ==")
    t_pre = int(np.argmin(np.abs(times - PRE_T)))
    t_post = int(np.argmin(np.abs(times - POST_T)))
    print(f"pre-onset sample: {times[t_pre]:.1f} ms, positive control: {times[t_post]:.1f} ms")

    all_conditions = {
        "raw": conditions["raw"],
        "brain_style": brain_style_zscore(conditions["raw"], sessions),
        "gru_processed": conditions["gru_processed"],
    }
    for name, Xc in all_conditions.items():
        for tag, t in [("pre", t_pre), ("post", t_post)]:
            rdm = category_rdm(Xc[:, t, :], labels, cats)
            r2, p = perm_test(rdm, model_stack)
            print(f"{name:14s} {tag:5s} t={times[t]:7.1f} ms  R2={r2:.4f}  p={p:.4f}")

    print("\nReading:")
    print("  post rows should be clearly significant (positive control).")
    print("  pre raw/brain_style flat, pre gru_processed significant -> process_data leaks.")
    print("  pre raw already significant -> structure is in the data (check Step 1).")
    print("  all pre rows flat -> look at the model (architecture, hidden-state init).")


# ============================== MAIN ==============================
def main():
    conditions, times, labels, sessions, cats = load_trials()
    assert set(np.unique(labels)) == set(cats), "trial labels do not match RDM categories"
    print(f"Trials: {len(labels)}, time samples: {len(times)}, categories: {len(cats)}")

    model_stack, names = build_model_stack(cats)
    print(f"Model RDMs used ({len(names)}): {names}")

    step1_category_session(labels, sessions)
    step2_norm_dependence(conditions["raw"], times)
    step3_input_test(conditions, times, labels, sessions, cats, model_stack)


if __name__ == "__main__":
    main()