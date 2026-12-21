"""
kietzmann_decomposition.py

RDM decomposition analysis, following the GLM-based unique-variance approach in
Kietzmann, Spoerer, Sorensen, Cichy, Hauk & Kriegeskorte (2019), PNAS.

For each timepoint, the empirical (brain or GRU hidden-state) category RDM is
fit as a non-negative weighted sum of binary "model" RDMs built from semantic
stimulus dimensions (animacy, face, mammal, natural, artificial, ...):

    empirical_RDM ~= w1 * model_RDM_1 + w2 * model_RDM_2 + ... + wK * model_RDM_K   (w_k >= 0)

The resulting weight timecourses show *when* each semantic dimension emerges
in the representational geometry, and can be directly compared between brain
ROIs (V1/V4/IT) and the GRU hidden state.

Usage:
    python kietzmann_decomposition.py \
        --results-dir /share/klab/danthes/rdaubert/GRU/results/rdms \
        --meta-csv /share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv \
        --output-dir /share/klab/danthes/rdaubert/GRU/results/kietzmann_decomposition



     python /share/klab/danthes/rdaubert/GRU/scripts/RDM_pipeline/kitzmann_decomposition.py     --results-dir /share/klab/danthes/rdaubert/GRU/results/rdms     --meta-csv /share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv     --output-dir /share/klab/danthes/rdaubert/GRU/results/kietzmann_decomposition

python /share/klab/danthes/rdaubert/GRU/scripts/RDM_pipeline/kitzmann_decomposition.py \
  --run-name "monkeyF_rnn_lfp_-50-350_loss_at_all_TS" \
  --results-dir /share/klab/danthes/rdaubert/GRU/results/rdms \
  --meta-csv /share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv \
  --output-base-dir /share/klab/danthes/rdaubert/GRU/results/kietzmann_decomposition \
  --gru-rdm-files \
    V1:monkeyF_rnn_lfp_-50-350_loss_at_all_TS_V1_GRU_averaged_rdms.pkl \
    V4:monkeyF_rnn_lfp_-50-350_loss_at_all_TS_V4_GRU_averaged_rdms.pkl \
    IT:monkeyF_rnn_lfp_-50-350_loss_at_all_TS_IT_GRU_averaged_rdms.pkl


"""



# =============================================================================
# SECTION 1: IMPORTS & CONFIG
# =============================================================================

import os
import sys
import pickle
import argparse
import itertools
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import rankdata, pearsonr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- Defaults (overridable via CLI) ----------------------------------------

DEFAULT_RESULTS_DIR = "results/rdms"
DEFAULT_META_CSV = "datasets/stimulus_information.csv"
DEFAULT_OUTPUT_DIR = "results/kietzmann_decomposition"

# Brain RDM files, relative to --results-dir
BRAIN_RDM_FILES = {
    "V1": "V1_rdms_restandardized.pkl",
    "V4": "V4_rdms_restandardized.pkl",
    "IT": "IT_rdms_restandardized.pkl",
}

# Fold-averaged GRU hidden-state RDM files, relative to --results-dir
# (produced by run_all_category_emergence.py's auto-averaging step, or
#  written directly by an averaging script — see project context doc)
# Fold-averaged GRU hidden-state RDM files, relative to --results-dir
GRU_RDM_FILES = {
    "V1": "monkeyF_rnn_lfp_-50-350_loss_at_all_TS_V1_GRU_averaged_rdms.pkl",
    "V4": "monkeyF_rnn_lfp_-50-350_loss_at_all_TS_V4_GRU_averaged_rdms.pkl",
    "IT": "monkeyF_rnn_lfp_-50-350_loss_at_all_TS_IT_GRU_averaged_rdms.pkl",
}

ROI_ORDER = ["V1", "V4", "IT"]

# Semantic columns in stimulus_information.csv to build binary model RDMs from.
# Each entry: model_name -> (dataframe_column, kind)
#   kind="binary01"  -> column already 0/1 (or boolean-like); "same category" = same value
#   Columns are pulled dynamically (see build_model_dimension_list) so this list
#   just controls *which* of the available columns to use and in what order.
MODEL_DIMENSIONS = [
    "animate",
    "human_face",
    "human",
    "mammal",
    "non_mammal",
    "body_parts",
    "natural",
    "artificial",
    "food",
    "tools",
    "vehicles",
    "furniture",
]

# Plot colors, kept consistent across all figures
ROI_COLORS = {"V1": "#4C72B0", "V4": "#DD8452", "IT": "#55A868"}
SOURCE_LINESTYLES = {"brain": "-", "gru": "--"}


# =============================================================================
# SECTION 2: DATA LOADING
# =============================================================================

def load_pickle(pkl_path):
    """
    Load a standard-format RDM pickle: {'rdms', 'times', 'categories', ...}.

    Returns
    -------
    dict with at least 'rdms' [n_times, n_cats, n_cats], 'times' [n_times],
    'categories' [n_cats].

    Raises
    ------
    FileNotFoundError if the path doesn't exist.
    ValueError if the loaded object is missing required keys.
    """
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"RDM pickle not found: {pkl_path}")

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    required_keys = {"rdms", "times", "categories"}
    missing = required_keys - set(data.keys())
    if missing:
        raise ValueError(f"{pkl_path} is missing required keys: {missing}")

    rdms = np.asarray(data["rdms"])
    times = np.asarray(data["times"])
    categories = np.asarray(data["categories"])

    print_progress(
        f"Loaded {os.path.basename(pkl_path)}: "
        f"rdms={rdms.shape}, times={times.min():.0f}-{times.max():.0f}ms "
        f"({len(times)} pts), n_categories={len(categories)}"
    )

    data["rdms"] = rdms
    data["times"] = times
    data["categories"] = categories
    return data


def validate_rdm_shape(rdm):
    """
    Check that `rdm` is a well-formed RDM movie: [n_times, n_stim, n_stim],
    square per timepoint, finite, and symmetric-ish (diagonal near zero).

    Returns True if valid, raises ValueError otherwise.
    """
    if rdm.ndim != 3:
        raise ValueError(f"Expected 3D RDM movie [n_times, n_stim, n_stim], got shape {rdm.shape}")

    n_times, n1, n2 = rdm.shape
    if n1 != n2:
        raise ValueError(f"RDM is not square per timepoint: {n1} vs {n2}")

    if not np.all(np.isfinite(rdm)):
        n_bad = np.sum(~np.isfinite(rdm))
        raise ValueError(f"RDM contains {n_bad} non-finite values (NaN/Inf)")

    diag_vals = np.stack([np.diag(rdm[t]) for t in range(n_times)])
    if np.nanmax(np.abs(diag_vals)) > 1e-2:
        print_progress(
            f"  WARNING: RDM diagonal not near zero (max |diag|={np.nanmax(np.abs(diag_vals)):.4f}) "
            f"— check this is a distance matrix, not a similarity matrix."
        )

    return True


def load_stimulus_metadata(csv_path):
    """
    Load the stimulus_information.csv metadata table.

    Returns
    -------
    pd.DataFrame indexed so that category-level lookups are easy. Assumes
    one row per category is derivable via groupby('category') if the CSV is
    at the image level (10 images/category), OR the CSV is already at the
    category level. Handles both.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if "category" not in df.columns:
        raise ValueError(f"Expected a 'category' column in {csv_path}, found: {list(df.columns)}")

    print_progress(f"Loaded metadata: {len(df)} rows, {df['category'].nunique()} unique categories")
    return df


def build_category_level_metadata(meta_df, model_dimensions):
    """
    Collapse image-level metadata to one row per category, keeping only the
    binary semantic columns requested in `model_dimensions` (+ 'category').

    A category is assigned a dimension value of 1 if the MAJORITY of its
    images have that value (handles any label noise at the image level;
    for a clean, curated stimulus set like miniTHINGS this is normally
    unanimous within a category).
    """
    available = [c for c in model_dimensions if c in meta_df.columns]
    missing = [c for c in model_dimensions if c not in meta_df.columns]
    if missing:
        print_progress(f"  NOTE: model dimensions not found in metadata, skipping: {missing}")

    cat_df = (
        meta_df.groupby("category")[available]
        .mean()
        .round()  # majority vote -> 0/1
        .astype(int)
        .reset_index()
    )
    return cat_df, available


def load_all_data(brain_paths, gru_paths, meta_csv):
    """
    Load brain RDMs, GRU RDMs, and stimulus metadata; validate shapes and
    that category lists agree across sources.

    Parameters
    ----------
    brain_paths : dict[str, str]  ROI name -> pkl path
    gru_paths   : dict[str, str]  ROI name -> pkl path
    meta_csv    : str             path to stimulus_information.csv

    Returns
    -------
    dict:
        {
          'brain': {roi: {rdms, times, categories}},
          'gru':   {roi: {rdms, times, categories}},
          'meta_df': DataFrame,
        }
    """
    print_progress("=== Loading brain RDMs ===")
    brain_data = {}
    for roi, path in brain_paths.items():
        d = load_pickle(path)
        validate_rdm_shape(d["rdms"])
        brain_data[roi] = d

    print_progress("=== Loading GRU RDMs ===")
    gru_data = {}
    for roi, path in gru_paths.items():
        d = load_pickle(path)
        validate_rdm_shape(d["rdms"])
        gru_data[roi] = d

    print_progress("=== Loading stimulus metadata ===")
    meta_df = load_stimulus_metadata(meta_csv)

    # Cross-check category lists agree across all loaded sources
    all_sources = {**{f"brain_{k}": v for k, v in brain_data.items()},
                   **{f"gru_{k}": v for k, v in gru_data.items()}}
    ref_name, ref_data = next(iter(all_sources.items()))
    ref_cats = set(ref_data["categories"])
    for name, d in all_sources.items():
        cats = set(d["categories"])
        if cats != ref_cats:
            only_ref = ref_cats - cats
            only_this = cats - ref_cats
            raise ValueError(
                f"Category mismatch between '{ref_name}' and '{name}'. "
                f"In {ref_name} only: {list(only_ref)[:5]}... "
                f"In {name} only: {list(only_this)[:5]}..."
            )

    meta_cats = set(meta_df["category"].unique())
    if not ref_cats.issubset(meta_cats):
        raise ValueError(
            f"{len(ref_cats - meta_cats)} RDM categories not found in metadata CSV, "
            f"e.g. {list(ref_cats - meta_cats)[:5]}"
        )

    print_progress("All category lists match across brain, GRU, and metadata. OK.")

    return {"brain": brain_data, "gru": gru_data, "meta_df": meta_df}


# =============================================================================
# SECTION 3: MODEL RDM CREATION
# =============================================================================

def create_binary_rdm(categories, dimension_values, positive_value=1):
    """
    Build a binary model RDM from a per-category dimension.

    Parameters
    ----------
    categories : array-like [n_stim]  category names, defines row/col order
    dimension_values : dict[category -> value]  e.g. {'dog': 1, 'chair': 0}
    positive_value : the value that denotes membership in the "positive" group
                     (only really matters for interpretability; the RDM itself
                     is symmetric in same/different regardless).

    Returns
    -------
    np.ndarray [n_stim, n_stim]:
        0 where both stimuli share the same dimension value ("same"),
        1 where they differ ("different").
        Diagonal is 0.
    """
    n = len(categories)
    values = np.array([dimension_values[c] for c in categories])
    # Pairwise "different" indicator
    rdm = (values[:, None] != values[None, :]).astype(float)
    np.fill_diagonal(rdm, 0.0)
    return rdm


def create_all_model_rdms(categories, meta_df, model_dimensions=MODEL_DIMENSIONS):
    """
    Build binary model RDMs ensuring the order matches the Brain RDM's categories.
    """
    # 1. Create a map: {category_name: {dim1: val, dim2: val, ...}}
    # This ensures we can look up values by category name regardless of CSV order
    meta_mapped = meta_df.groupby('category').first().to_dict('index')

    model_rdms = {}
    n_stim = len(categories)

    for dim in model_dimensions:
        if dim not in meta_df.columns:
            print(f"  Skipping {dim}: not in CSV")
            continue

        # 2. EXTRACT values in the EXACT order of the 'categories' list from the pkl
        # This is the most important line in the script
        dim_values = np.array([meta_mapped.get(cat, {}).get(dim, 0) for cat in categories])

        # 3. Build the binary RDM
        # 0 if same value, 1 if different
        rdm = (dim_values[:, None] != dim_values[None, :]).astype(float)

        # Check for degenerate columns (all 0s or all 1s)
        if np.std(rdm) == 0:
            print(f"  Skipping {dim}: no variance")
            continue

        model_rdms[dim] = rdm

    print(f"Built {len(model_rdms)} model RDMs: {list(model_rdms.keys())}")
    return model_rdms


def normalize_rdms(model_rdms):
    """
    Scale each model RDM to [0, 1] range (binary RDMs are already {0,1}, but
    this keeps the function generalizable to non-binary model RDMs added later).

    Returns
    -------
    dict[str, np.ndarray] normalized copy of model_rdms
    """
    normalized = {}
    for name, rdm in model_rdms.items():
        rmin, rmax = rdm.min(), rdm.max()
        if rmax - rmin < 1e-12:
            normalized[name] = np.zeros_like(rdm)
        else:
            normalized[name] = (rdm - rmin) / (rmax - rmin)
    return normalized


# Add this to kietzmann_decomposition.py after creating model_rdms:

def plot_model_rdm_correlations(model_rdms, output_dir):
    """Correlate model RDMs to see which dimensions co-vary."""
    names = list(model_rdms.keys())
    n = len(names)
    corr_matrix = np.zeros((n, n))

    for i, name_i in enumerate(names):
        for j, name_j in enumerate(names):
            iu = np.triu_indices_from(model_rdms[name_i], k=1)
            v_i = model_rdms[name_i][iu]
            v_j = model_rdms[name_j][iu]
            r, _ = pearsonr(v_i, v_j)
            corr_matrix[i, j] = r

    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.set_yticklabels(names)

    # Annotate cells
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f'{corr_matrix[i, j]:.2f}',
                    ha='center', va='center', color='white' if abs(corr_matrix[i, j]) > 0.5 else 'black',
                    fontsize=8)

    plt.colorbar(im, ax=ax, label='Correlation between model RDMs')
    ax.set_title('Model RDM Intercorrelations (checking for redundancy)')
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'model_rdm_correlations.png'), dpi=150)
    plt.close(fig)
    print_progress(f"Saved model RDM correlations -> {output_dir}/model_rdm_correlations.png")




def visualize_model_rdms(model_rdms, output_dir):
    """
    Plot a grid of heatmaps, one per model RDM (rank-transformed for display).
    Saves to {output_dir}/model_rdms.png.
    """
    os.makedirs(output_dir, exist_ok=True)
    n_models = len(model_rdms)
    n_cols = min(4, n_models)
    n_rows = int(np.ceil(n_models / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.2 * n_rows), squeeze=False)
    axes_flat = axes.flatten()

    for i, (name, rdm) in enumerate(model_rdms.items()):
        ax = axes_flat[i]
        disp = rank_transform_rdm(rdm)
        im = ax.imshow(disp, cmap="viridis", vmin=0, vmax=1)
        ax.set_title(name, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    for j in range(len(model_rdms), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Model RDMs (rank-transformed for display)", fontsize=13)
    fig.tight_layout()
    out_path = os.path.join(output_dir, "model_rdms.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print_progress(f"Saved model RDM grid -> {out_path}")


# =============================================================================
# SECTION 4: DECOMPOSITION (CORE MATH)
# =============================================================================
def decompose_single_rdm(empirical_rdm_matrix, model_rdms, model_names=None):
    """
    Fit empirical_rdm ~= sum_k w_k * model_rdms[k], w_k >= 0, via NNLS on the
    upper-triangle (off-diagonal) entries.

    Parameters
    ----------
    empirical_rdm_matrix : np.ndarray [n_stim, n_stim]
    model_rdms : dict[str, np.ndarray] OR np.ndarray [n_models, n_cats, n_cats]
    model_names : list[str], optional
        Required if model_rdms is a numpy array; ignored if dict

    Returns
    -------
    weights : np.ndarray [n_models]   NNLS regression weights
    variance_explained : float        R^2 of the fit
    """
    if isinstance(model_rdms, dict):
        # Original behavior: dict input
        model_names = list(model_rdms.keys())
        y = extract_upper_triangle(empirical_rdm_matrix)
        X = np.column_stack([extract_upper_triangle(model_rdms[name]) for name in model_names])
    else:
        # New behavior: numpy array input [n_models, n_cats, n_cats]
        if model_names is None:
            raise ValueError("model_names required when model_rdms is a numpy array")
        y = extract_upper_triangle(empirical_rdm_matrix)
        # ✅ Extract upper triangle from each model RDM
        X = np.column_stack([extract_upper_triangle(model_rdms[i]) for i in range(model_rdms.shape[0])])

    # Z-score
    y = (y - np.mean(y)) / (np.std(y) + 1e-8)
    X = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-8)

    weights, _residual = nnls(X, y)

    y_pred = X @ weights
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    variance_explained = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return weights, variance_explained


def decompose_rdm_movie(empirical_rdm_movie, model_rdms_array, model_names, roi_name=""):
    """
    Decompose RDM movie using NNLS.

    Args:
        empirical_rdm_movie: [n_times, n_cats, n_cats]
        model_rdms_array: [n_comps, n_pairs] — numpy array of model RDMs
        model_names: List of component names
        roi_name: For logging

    Returns:
        decomp: Dict with keys 'weights' [n_times, n_comps], 'total_r2' [n_times], 'model_names'
    """
    n_times = empirical_rdm_movie.shape[0]
    n_comps = model_rdms_array.shape[0]

    weights_timecourse = np.zeros((n_times, n_comps))
    total_r2_timecourse = np.zeros(n_times)

    for t in range(n_times):
        weights, total_r2 = decompose_single_rdm(
            empirical_rdm_movie[t],
            model_rdms_array,
            model_names
        )
        weights_timecourse[t, :] = weights
        total_r2_timecourse[t] = total_r2

    return {
        "weights": weights_timecourse,
        "variance_explained": total_r2_timecourse,
        "model_names": model_names,
    }


def extract_peaks_and_timing(weights, timepoints):
    """
    For each model/component, find the peak weight and the time it occurs.

    Parameters
    ----------
    weights : np.ndarray [n_times, n_models]
    timepoints : np.ndarray [n_times]

    Returns
    -------
    dict:
        'peak_weight': np.ndarray [n_models]
        'peak_time': np.ndarray [n_models]  (ms)
    """
    peak_idx = np.argmax(weights, axis=0)
    peak_weight = weights[peak_idx, np.arange(weights.shape[1])]
    peak_time = timepoints[peak_idx]
    return {"peak_weight": peak_weight, "peak_time": peak_time}


# =============================================================================
# SECTION 4b: UNIQUE VARIANCE ANALYSIS (GLM approach)
# =============================================================================

def compute_r2(X, y, weights):
    """Compute R² given design matrix X, target y, and weights."""
    y_pred = X @ wunieights
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return r2


def decompose_single_rdm_unique_variance(rdm_t, model_rdms, model_names):
    """
    OLS unique variance with proper z-scoring (once at the beginning).
    
    Returns
    -------
    unique_r2 : np.ndarray [n_comps]  unique R² for each component
    r2_full : float                    total R² when all components included
    """
    from sklearn.linear_model import LinearRegression

    # Extract vectors
    rdm_t_vec = extract_upper_triangle(rdm_t)
    X_raw = np.column_stack([extract_upper_triangle(model_rdms[i]) for i in range(model_rdms.shape[0])])

    # ✅ Z-SCORE EVERYTHING ONCE
    y = (rdm_t_vec - np.mean(rdm_t_vec)) / (np.std(rdm_t_vec) + 1e-8)
    X_full = (X_raw - np.mean(X_raw, axis=0, keepdims=True)) / \
             (np.std(X_raw, axis=0, keepdims=True) + 1e-8)

    # Fit on full set
    model_full = LinearRegression()
    model_full.fit(X_full, y)
    r2_full = model_full.score(X_full, y)

    unique_r2 = np.zeros(len(model_names))

    # ✅ DELETE FROM ALREADY-Z-SCORED X
    for k in range(len(model_names)):
        mask = np.arange(X_full.shape[1]) != k  # Delete from z-scored X!
        X_minus_k = X_full[:, mask]  # Already z-scored

        # Fit OLS on reduced set (no re-z-scoring)
        model_minus_k = LinearRegression()
        model_minus_k.fit(X_minus_k, y)
        r2_minus_k = model_minus_k.score(X_minus_k, y)

        # Unique R²
        unique_r2[k] = max(0, r2_full - r2_minus_k)

    return unique_r2, r2_full


def decompose_rdm_movie_unique_variance(empirical_rdm_movie, model_rdms, model_names):
    """
    Compute unique variance timecourse for RDM movie (all timepoints).

    Args:
        empirical_rdm_movie: [n_times, n_cats, n_cats] — brain or GRU RDM movie
        model_rdms: [n_comps, n_pairs] — model RDMs (semantic dimensions)
        model_names: List of component names (e.g., ['animate', 'mammal', ...])

    Returns:
        unique_r2_timecourse: [n_times, n_comps] — unique R² for each dimension over time
        full_r2_timecourse: [n_times] — full model R² at each timepoint
    """
    from scipy.spatial.distance import squareform

    n_times = empirical_rdm_movie.shape[0]
    n_comps = len(model_names)

    unique_r2_timecourse = np.zeros((n_times, n_comps))
    full_r2_timecourse = np.zeros(n_times)

    for t in range(n_times):
        # Get unique R² for this timepoint
        u_r2, r2_full = decompose_single_rdm_unique_variance(
            empirical_rdm_movie[t],  # [n_cats, n_cats] at timepoint t
            model_rdms,  # [n_comps, n_pairs]
            model_names  # list of component names
        )

        unique_r2_timecourse[t, :] = u_r2
        full_r2_timecourse[t] = r2_full

    return unique_r2_timecourse, full_r2_timecourse


def plot_unique_variance_emergence(unique_variance_dict, timepoints, output_dir, source_label="brain",
                                   model_names=None):
    """
    Plot unique variance emergence over time for each semantic dimension.
    """
    if model_names is None:
        first_roi = list(unique_variance_dict.keys())[0]
        n_comps = unique_variance_dict[first_roi].shape[1] if hasattr(unique_variance_dict[first_roi],
                                                                      'shape') else len(
            unique_variance_dict[first_roi][0])
        model_names = [f"Component {i}" for i in range(n_comps)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for idx, roi in enumerate(["V1", "V4", "IT"]):
        if roi not in unique_variance_dict:
            axes[idx].text(0.5, 0.5, f"No data", ha='center', va='center')
            axes[idx].set_title(roi)
            continue

        unique_r2 = unique_variance_dict[roi]

        # ✅ DEBUG
        print(f"DEBUG {roi}: type={type(unique_r2)}, shape={getattr(unique_r2, 'shape', 'N/A')}")

        if isinstance(unique_r2, tuple):
            print(f"  ERROR: Got tuple, lengths: {[len(x) for x in unique_r2]}")
            raise TypeError(f"{roi} unique_r2 is a tuple, not array!")

        for comp_idx, comp_name in enumerate(model_names):
            axes[idx].plot(timepoints, unique_r2[:, comp_idx], label=comp_name, linewidth=2)

        axes[idx].set_xlabel("Time (ms)")
        axes[idx].set_ylabel("Unique R²")
        axes[idx].set_title(f"{roi} ({source_label})")
        axes[idx].legend(loc='best', fontsize=8)
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(output_dir, f"unique_variance_emergence_{source_label}.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print_progress(f"Saved unique variance emergence plot -> {output_path}")


def plot_unique_vs_total_variance(brain_unique, brain_decomp, gru_unique, gru_decomp,
                                  brain_times, gru_times, output_dir, model_names=None):
    """
    Compare unique variance (OLS) vs total variance (NNLS) for brain and GRU.

    Args:
        brain_unique: Dict[roi, [n_times, n_comps]] — OLS unique R²
        brain_decomp: Dict[roi, {weights, variance_explained}] — NNLS total R²
        gru_unique: Dict[roi, [n_times, n_comps]]
        gru_decomp: Dict[roi, {weights, variance_explained}]
        brain_times, gru_times: Time arrays
        output_dir: Where to save
        model_names: List of component names
    """
    if model_names is None:
        n_comps = brain_unique[list(brain_unique.keys())[0]].shape[1]
        model_names = [f"Component {i}" for i in range(n_comps)]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    for idx, roi in enumerate(["V1", "V4", "IT"]):
        # Brain: unique variance
        if roi in brain_unique:
            unique_sum = np.sum(brain_unique[roi], axis=1)  # Sum across components per timepoint
            axes[0, idx].plot(brain_times, unique_sum, label="Unique (OLS)", linewidth=2)
            axes[0, idx].plot(brain_times, brain_decomp[roi]["variance_explained"],
                              label="Total (NNLS)", linewidth=2, linestyle='--')
        axes[0, idx].set_title(f"{roi} (brain)")
        axes[0, idx].set_ylabel("R²")
        axes[0, idx].legend()
        axes[0, idx].grid(True, alpha=0.3)

        # GRU: unique variance
        if roi in gru_unique:
            unique_sum = np.sum(gru_unique[roi], axis=1)
            axes[1, idx].plot(gru_times, unique_sum, label="Unique (OLS)", linewidth=2)
            axes[1, idx].plot(gru_times, gru_decomp[roi]["variance_explained"],
                              label="Total (NNLS)", linewidth=2, linestyle='--')
        axes[1, idx].set_title(f"{roi} (GRU)")
        axes[1, idx].set_xlabel("Time (ms)")
        axes[1, idx].set_ylabel("R²")
        axes[1, idx].legend()
        axes[1, idx].grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(output_dir, "unique_vs_total_variance_comparison.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print_progress(f"Saved unique vs total variance comparison -> {output_path}")


# =============================================================================
# SECTION 5: VISUALIZATION
# =============================================================================

def plot_component_emergence(all_decomp_results, timepoints, output_dir, source_label=""):
    """
    Grid of subplots, one per model/component, showing V1/V4/IT timecourses
    on the same axes.

    ✅ All subplots share the same y-axis scale (global min/max across all components/ROIs).

    Parameters
    ----------
    all_decomp_results : dict[roi_name -> decompose_rdm_movie() output]
                          (all entries must share the same model_names/order)
    timepoints : np.ndarray [n_times]  (must match all_decomp_results' time axis)
    output_dir : str
    source_label : str, e.g. "brain" or "gru", used in filename/title
    """
    os.makedirs(output_dir, exist_ok=True)
    model_names = next(iter(all_decomp_results.values()))["model_names"]
    n_models = len(model_names)
    n_cols = min(4, n_models)
    n_rows = int(np.ceil(n_models / n_cols))

    # ✅ Compute global y-axis limits across all ROIs and components
    y_min, y_max = np.inf, -np.inf
    for roi in all_decomp_results.keys():
        y_min = min(y_min, all_decomp_results[roi]["weights"].min())
        y_max = max(y_max, all_decomp_results[roi]["weights"].max())

    # Add 5% padding
    y_range = y_max - y_min if y_max > y_min else 1.0
    y_min -= 0.05 * y_range
    y_max += 0.05 * y_range

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 2.8 * n_rows), squeeze=False)
    axes_flat = axes.flatten()

    for i, model_name in enumerate(model_names):
        ax = axes_flat[i]
        for roi in ROI_ORDER:
            if roi not in all_decomp_results:
                continue
            res = all_decomp_results[roi]
            ax.plot(
                timepoints, res["weights"][:, i],
                label=roi, color=ROI_COLORS.get(roi, None), linewidth=1.8,
            )
        ax.axvline(0, color="gray", linewidth=0.6, linestyle=":")
        ax.set_title(model_name, fontsize=10)
        ax.set_xlabel("Time (ms)", fontsize=8)
        ax.set_ylabel("NNLS weight", fontsize=8)
        ax.set_ylim(y_min, y_max)  # ✅ Apply global limits
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7, loc="upper left")

    for j in range(n_models, len(axes_flat)):
        axes_flat[j].axis("off")

    title = f"Component emergence over time ({source_label})" if source_label else "Component emergence over time"
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fname = f"component_emergence_{source_label}.png" if source_label else "component_emergence.png"
    out_path = os.path.join(output_dir, fname)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print_progress(f"Saved component emergence plot -> {out_path}")


def plot_variance_explained(all_decomp_results, timepoints, output_dir, source_label=""):
    """
    Single plot: total model fit quality (R^2) over time, one line per ROI.
    """
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))

    for roi in ROI_ORDER:
        if roi not in all_decomp_results:
            continue
        res = all_decomp_results[roi]
        ax.plot(
            timepoints, res["variance_explained"],
            label=roi, color=ROI_COLORS.get(roi, None), linewidth=2,
        )

    ax.axvline(0, color="gray", linewidth=0.6, linestyle=":")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Variance explained (R²)")
    title = f"Model fit quality over time ({source_label})" if source_label else "Model fit quality over time"
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fname = f"variance_explained_{source_label}.png" if source_label else "variance_explained.png"
    out_path = os.path.join(output_dir, fname)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print_progress(f"Saved variance explained plot -> {out_path}")


def plot_brain_vs_gru_comparison(brain_decomp, gru_decomp, brain_times, gru_times, output_dir):
    """
    For each ROI, one figure with a grid of subplots (one per component),
    overlaying the brain timecourse and GRU timecourse in each panel.

    Note: brain and GRU RDM movies span different time ranges/resolutions
    (brain: -50 to 400ms; GRU: 50 to 240ms), so each source is plotted on
    its own native time axis within the shared panel rather than resampled.

    Saves one PNG per ROI: brain_vs_gru_{roi}.png
    """
    os.makedirs(output_dir, exist_ok=True)

    for roi in ROI_ORDER:
        if roi not in brain_decomp or roi not in gru_decomp:
            continue
        b_res = brain_decomp[roi]
        g_res = gru_decomp[roi]
        model_names = b_res["model_names"]
        n_models = len(model_names)
        n_cols = min(4, n_models)
        n_rows = int(np.ceil(n_models / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 2.8 * n_rows), squeeze=False)
        axes_flat = axes.flatten()

        for i, model_name in enumerate(model_names):
            ax = axes_flat[i]
            ax.plot(brain_times, b_res["weights"][:, i], label="Brain",
                     color=ROI_COLORS.get(roi, "black"), linestyle=SOURCE_LINESTYLES["brain"], linewidth=1.8)
            ax.plot(gru_times, g_res["weights"][:, i], label="GRU",
                     color=ROI_COLORS.get(roi, "black"), linestyle=SOURCE_LINESTYLES["gru"], linewidth=1.8, alpha=0.8)
            ax.axvline(0, color="gray", linewidth=0.6, linestyle=":")
            ax.set_title(model_name, fontsize=10)
            ax.set_xlabel("Time (ms)", fontsize=8)
            ax.set_ylabel("NNLS weight", fontsize=8)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.legend(fontsize=7, loc="upper left")

        for j in range(n_models, len(axes_flat)):
            axes_flat[j].axis("off")

        fig.suptitle(f"Brain vs GRU component emergence — {roi}", fontsize=13)
        fig.tight_layout()
        out_path = os.path.join(output_dir, f"brain_vs_gru_{roi}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print_progress(f"Saved brain-vs-GRU comparison -> {out_path}")


def plot_model_rdms(model_rdms, output_dir):
    """Thin wrapper kept for structural parity with the plan; delegates to
    visualize_model_rdms (Section 3), which already does this."""
    visualize_model_rdms(model_rdms, output_dir)


def plot_unique_variance_grid(unique_variance_dict, timepoints, output_dir, source_label="",
                              model_names=None):
    """
    One large grid figure with all semantic components side-by-side.
    Each subplot shows unique R² emergence for one component across V1/V4/IT.

    ✅ All subplots share the same y-axis scale (global min/max across all components/ROIs).

    Parameters
    ----------
    unique_variance_dict : dict[roi -> np.ndarray [n_times, n_comps]]
    timepoints : np.ndarray [n_times]
    output_dir : str
    source_label : str (e.g., "brain" or "gru")
    model_names : list[str], optional
    """
    os.makedirs(output_dir, exist_ok=True)

    if model_names is None:
        first_roi = list(unique_variance_dict.keys())[0]
        n_comps = unique_variance_dict[first_roi].shape[1]
        model_names = [f"Component {i}" for i in range(n_comps)]

    n_models = len(model_names)
    n_cols = min(4, n_models)
    n_rows = int(np.ceil(n_models / n_cols))

    # ✅ Compute global y-axis limits across all ROIs and components
    y_min, y_max = np.inf, -np.inf
    for roi in unique_variance_dict.keys():
        y_min = min(y_min, unique_variance_dict[roi].min())
        y_max = max(y_max, unique_variance_dict[roi].max())

    # Add 5% padding
    y_range = y_max - y_min
    y_min -= 0.05 * y_range
    y_max += 0.05 * y_range

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 3.2 * n_rows), squeeze=False)
    axes_flat = axes.flatten()

    for i, comp_name in enumerate(model_names):
        ax = axes_flat[i]

        for roi in ROI_ORDER:
            if roi not in unique_variance_dict:
                continue
            unique_r2 = unique_variance_dict[roi]
            ax.plot(timepoints, unique_r2[:, i],
                    label=roi, color=ROI_COLORS[roi], linewidth=1.8)

        ax.axvline(0, color="gray", linewidth=0.6, linestyle=":", alpha=0.7)
        ax.set_xlabel("Time (ms)", fontsize=8)
        ax.set_ylabel("Unique R²", fontsize=8)
        ax.set_title(comp_name, fontsize=10)
        ax.set_ylim(y_min, y_max)  # ✅ Apply global limits
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(fontsize=8, loc='best')

    # Hide unused subplots
    for j in range(n_models, len(axes_flat)):
        axes_flat[j].axis("off")

    title = f"Unique variance emergence ({source_label})" if source_label else "Unique variance emergence"
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fname = f"unique_variance_grid_{source_label}.png" if source_label else "unique_variance_grid.png"
    out_path = os.path.join(output_dir, fname)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print_progress(f"Saved unique variance grid -> {out_path}")


def plot_unique_variance_brain_vs_gru_grid(brain_unique, gru_unique,
                                           brain_times, gru_times, output_dir,
                                           model_names=None):
    """
    Grid of subplots with all semantic components, each showing brain vs GRU
    unique R² overlaid on the same axes.

    ✅ All subplots share the same y-axis scale (global min/max across all components/ROIs/sources).

    Layout: 4 columns per row, one row per component.

    Parameters
    ----------
    brain_unique : dict[roi -> np.ndarray [n_times_brain, n_comps]]
    gru_unique : dict[roi -> np.ndarray [n_times_gru, n_comps]]
    brain_times, gru_times : np.ndarray
    output_dir : str
    model_names : list[str], optional
    """
    os.makedirs(output_dir, exist_ok=True)

    if model_names is None:
        first_roi = list(brain_unique.keys())[0]
        n_comps = brain_unique[first_roi].shape[1]
        model_names = [f"Component {i}" for i in range(n_comps)]

    n_models = len(model_names)
    n_cols = min(4, n_models)
    n_rows = int(np.ceil(n_models / n_cols))

    # ✅ Compute global y-axis limits across ALL sources and ROIs
    y_min, y_max = np.inf, -np.inf
    for roi in brain_unique.keys():
        y_min = min(y_min, brain_unique[roi].min())
        y_max = max(y_max, brain_unique[roi].max())
    for roi in gru_unique.keys():
        y_min = min(y_min, gru_unique[roi].min())
        y_max = max(y_max, gru_unique[roi].max())

    # Add 5% padding
    y_range = y_max - y_min if y_max > y_min else 1.0
    y_min -= 0.05 * y_range
    y_max += 0.05 * y_range

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 3.2 * n_rows), squeeze=False)
    axes_flat = axes.flatten()

    for i, comp_name in enumerate(model_names):
        ax = axes_flat[i]

        for roi in ROI_ORDER:
            # Brain unique variance
            if roi in brain_unique:
                ax.plot(brain_times, brain_unique[roi][:, i],
                        label=f"{roi} (brain)", color=ROI_COLORS[roi],
                        linestyle=SOURCE_LINESTYLES["brain"], linewidth=1.6)

            # GRU unique variance
            if roi in gru_unique:
                ax.plot(gru_times, gru_unique[roi][:, i],
                        label=f"{roi} (GRU)", color=ROI_COLORS[roi],
                        linestyle=SOURCE_LINESTYLES["gru"], linewidth=1.6, alpha=0.7)

        ax.axvline(0, color="gray", linewidth=0.6, linestyle=":", alpha=0.7)
        ax.set_xlabel("Time (ms)", fontsize=8)
        ax.set_ylabel("Unique R²", fontsize=8)
        ax.set_title(comp_name, fontsize=10)
        ax.set_ylim(y_min, y_max)  # ✅ Apply global limits
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(fontsize=7, loc='best', ncol=2)

    # Hide unused subplots
    for j in range(n_models, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Unique variance: brain vs GRU", fontsize=13)
    fig.tight_layout()
    out_path = os.path.join(output_dir, "unique_variance_brainVsGRU_grid.png")
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print_progress(f"Saved brain vs GRU unique variance grid -> {out_path}")


# =============================================================================
# SECTION 6: COMPARISON & STATISTICS
# =============================================================================

def compute_timecourse_correlation(brain_weights, gru_weights):
    """
    Correlate brain and GRU weight timecourses per component.

    NOTE: only valid when both weight arrays share the same time axis
    (same n_times, same timepoints). Since brain and GRU RDM movies have
    different native time axes, callers must first interpolate one onto
    the other's timepoints (see compare_brain_vs_gru).

    Parameters
    ----------
    brain_weights, gru_weights : np.ndarray [n_times, n_models] (same n_times)

    Returns
    -------
    np.ndarray [n_models] Pearson correlations (NaN if either timecourse
    is constant, since correlation is undefined).
    """
    n_models = brain_weights.shape[1]
    correlations = np.full(n_models, np.nan)
    for k in range(n_models):
        b, g = brain_weights[:, k], gru_weights[:, k]
        if b.std() == 0 or g.std() == 0:
            continue
        r, _p = pearsonr(b, g)
        correlations[k] = r
    return correlations


def compute_peak_timing_lag(brain_weights, gru_weights, brain_times, gru_times):
    """
    Peak time for brain minus peak time for GRU, per component, in ms.
    Positive lag = brain component peaks later than GRU's.

    Parameters
    ----------
    brain_weights : np.ndarray [n_times_brain, n_models]
    gru_weights   : np.ndarray [n_times_gru, n_models]
    brain_times, gru_times : np.ndarray, each source's own time axis

    Returns
    -------
    np.ndarray [n_models]  lag in ms
    """
    n_models = brain_weights.shape[1]
    lags = np.zeros(n_models)
    for k in range(n_models):
        b_peak_t = brain_times[np.argmax(brain_weights[:, k])]
        g_peak_t = gru_times[np.argmax(gru_weights[:, k])]
        lags[k] = b_peak_t - g_peak_t
    return lags


def compare_brain_vs_gru(brain_results, gru_results, brain_times, gru_times):
    """
    For each ROI and component: timecourse correlation (on GRU's overlapping
    time window, brain interpolated onto GRU's timepoints) + peak timing lag
    (each on its own native time axis — lag doesn't require a shared axis).

    Parameters
    ----------
    brain_results, gru_results : dict[roi -> decompose_rdm_movie() output]
    brain_times, gru_times : np.ndarray, native time axes of each source

    Returns
    -------
    pd.DataFrame with columns: roi, component, correlation, peak_lag_ms,
                                brain_peak_time_ms, gru_peak_time_ms,
                                brain_peak_weight, gru_peak_weight
    """
    rows = []
    for roi in ROI_ORDER:
        if roi not in brain_results or roi not in gru_results:
            continue
        b_res = brain_results[roi]
        g_res = gru_results[roi]
        model_names = b_res["model_names"]

        # Restrict comparison to GRU's time window (brain covers a superset),
        # interpolating brain weights onto GRU's timepoints for correlation.
        gru_window_mask = (brain_times >= gru_times.min()) & (brain_times <= gru_times.max())
        b_peaks = extract_peaks_and_timing(b_res["weights"], brain_times)
        g_peaks = extract_peaks_and_timing(g_res["weights"], gru_times)
        lags = compute_peak_timing_lag(b_res["weights"], g_res["weights"], brain_times, gru_times)

        b_weights_interp = np.column_stack([
            np.interp(gru_times, brain_times, b_res["weights"][:, k])
            for k in range(len(model_names))
        ])
        correlations = compute_timecourse_correlation(b_weights_interp, g_res["weights"])

        for k, name in enumerate(model_names):
            rows.append({
                "roi": roi,
                "component": name,
                "correlation": correlations[k],
                "peak_lag_ms": lags[k],
                "brain_peak_time_ms": b_peaks["peak_time"][k],
                "gru_peak_time_ms": g_peaks["peak_time"][k],
                "brain_peak_weight": b_peaks["peak_weight"][k],
                "gru_peak_weight": g_peaks["peak_weight"][k],
            })

    return pd.DataFrame(rows)


def generate_summary_report(comparison_results, output_dir):
    """
    Print a formatted summary to console and save comparison_results as CSV.

    Also writes a short plain-language interpretation per ROI, flagging
    components with strong (|r|>0.6) vs weak brain-GRU correlation, based
    purely on the correlation numbers already computed — no new claims.
    """
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "brain_vs_gru_comparison.csv")
    comparison_results.to_csv(csv_path, index=False)
    print_progress(f"Saved comparison table -> {csv_path}")

    print("\n" + "=" * 70)
    print("KIETZMANN-STYLE RDM DECOMPOSITION — SUMMARY REPORT")
    print("=" * 70)

    for roi in ROI_ORDER:
        sub = comparison_results[comparison_results["roi"] == roi]
        if sub.empty:
            continue
        print(f"\n--- {roi} ---")
        sub_sorted = sub.sort_values("correlation", ascending=False)
        for _, row in sub_sorted.iterrows():
            r = row["correlation"]
            r_str = f"{r:+.2f}" if np.isfinite(r) else " n/a"
            print(
                f"  {row['component']:<18s} r={r_str}  "
                f"peak_lag={row['peak_lag_ms']:+.0f}ms  "
                f"(brain peak {row['brain_peak_time_ms']:.0f}ms, "
                f"GRU peak {row['gru_peak_time_ms']:.0f}ms)"
            )
        strong = sub[sub["correlation"] > 0.6]["component"].tolist()
        weak = sub[sub["correlation"] < 0.2]["component"].tolist()
        if strong:
            print(f"  Strongly brain-GRU-aligned components (r>0.6): {strong}")
        if weak:
            print(f"  Weakly aligned components (r<0.2): {weak}")

    print("\n" + "=" * 70 + "\n")

    report_path = os.path.join(output_dir, "summary_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Kietzmann-style RDM decomposition — summary report\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")
        f.write(comparison_results.to_string(index=False))
    print_progress(f"Saved text report -> {report_path}")


# =============================================================================
# SECTION 7: UTILITY FUNCTIONS
# =============================================================================

def rank_transform_rdm(rdm_square):
    """
    Rank-transform an RDM's off-diagonal entries to [0, 1] for display only
    (consistent with the convention used in rdm_movie_fixed.py / Kietzmann
    et al. 2019). Diagonal is left at 0. Raw values are untouched elsewhere;
    this is purely a visualization helper.
    """
    n = rdm_square.shape[0]
    iu = np.triu_indices(n, k=1)
    vals = rdm_square[iu]
    ranked = rankdata(vals)
    ranked_norm = (ranked - ranked.min()) / (ranked.max() - ranked.min() + 1e-12)

    disp = np.zeros_like(rdm_square, dtype=float)
    disp[iu] = ranked_norm
    disp[(iu[1], iu[0])] = ranked_norm  # mirror to lower triangle
    return disp


def extract_upper_triangle(rdm_matrix):
    """Extract the strict upper triangle (k=1, excludes diagonal) as a 1D vector."""
    iu = np.triu_indices_from(rdm_matrix, k=1)
    return rdm_matrix[iu]


def standardize_matrix(matrix):
    """Z-score normalize a 2D array (column-wise: mean 0, std 1 per column)."""
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    std_safe = np.where(std == 0, 1.0, std)
    return (matrix - mean) / std_safe


def print_progress(message):
    """Print a timestamped progress message."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}")


# =============================================================================
# SECTION 8: MAIN EXECUTION
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Kietzmann-style RDM decomposition (brain vs GRU)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single GRU model
  python kietzmann_decomposition.py \\
    --run-name "monkeyF_rnn_lfp_-50-350_loss_at_all_TS" \\
    --gru-rdm-files \\
      V1:monkeyF_rnn_lfp_-50-350_loss_at_all_TS_V1_GRU_averaged_rdms.pkl \\
      V4:monkeyF_rnn_lfp_-50-350_loss_at_all_TS_V4_GRU_averaged_rdms.pkl \\
      IT:monkeyF_rnn_lfp_-50-350_loss_at_all_TS_IT_GRU_averaged_rdms.pkl

  # Multiple time windows (run via SLURM array)
  sbatch --array=1-3 kietzmann_slurm.sh
        """)

    parser.add_argument("--run-name", type=str, required=True,
                        help="Name for this decomposition run (used for output folder)")

    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR,
                        help="Directory containing brain + GRU RDM pickles")

    parser.add_argument("--meta-csv", default=DEFAULT_META_CSV,
                        help="Path to stimulus_information.csv")

    parser.add_argument("--output-base-dir", default="results/kietzmann_decomposition",
                        help="Base output directory; run results saved to {output-base-dir}/{run-name}/")

    parser.add_argument("--gru-rdm-files", nargs="+", default=None,
                        help="GRU RDM filenames as 'ROI:filename' pairs. "
                             "Example: V1:model_V1.pkl V4:model_V4.pkl IT:model_IT.pkl. "
                             "If not provided, uses hardcoded GRU_RDM_FILES (for backwards compatibility).")

    parser.add_argument("--models", nargs="+", default=None,
                        help="Semantic dimensions to use (default: MODEL_DIMENSIONS in script)")

    return parser.parse_args()


def parse_gru_rdm_files(gru_rdm_arg, results_dir):
    """
    Parse --gru-rdm-files argument and return dict[roi -> full_path].

    Input format: ['V1:file1.pkl', 'V4:file2.pkl', 'IT:file3.pkl']
    Output: {'V1': '/path/to/results/file1.pkl', ...}
    """
    if gru_rdm_arg is None:
        # Use hardcoded defaults (backwards compatible)
        return {roi: os.path.join(results_dir, fname)
                for roi, fname in GRU_RDM_FILES.items()}

    gru_paths = {}
    for pair in gru_rdm_arg:
        if ":" not in pair:
            raise ValueError(f"Invalid GRU RDM spec: '{pair}'. Use format 'ROI:filename'")
        roi, filename = pair.split(":", 1)
        roi = roi.strip().upper()
        filename = filename.strip()

        if roi not in ["V1", "V4", "IT"]:
            raise ValueError(f"Invalid ROI: {roi}. Must be V1, V4, or IT.")

        gru_paths[roi] = os.path.join(results_dir, filename)

    return gru_paths


def analyze_dimension_variance(categories, meta_df, model_dimensions):
    """Which dimensions vary across the categories in this RDM?"""
    meta_mapped = meta_df.groupby('category').first().to_dict('index')

    for dim in model_dimensions:
        values = np.array([meta_mapped.get(cat, {}).get(dim, 0) for cat in categories])
        n_pos = (values == 1).sum()
        n_neg = (values == 0).sum()
        variance = np.var(values)
        print(f"  {dim:15s}: n_pos={n_pos:3d}, n_neg={n_neg:3d}, var={variance:.3f}")


#Validation

def verify_ols_accounting(brain_nnls_total, brain_ols_unique, gru_nnls_total, gru_ols_unique):
    """
    Check:
    1. OLS is internally additive (sum_unique ≈ r2_full)
    2. Report nesting gap = (NNLS - OLS) / NNLS as a feature, not a bug
    """
    print("\n" + "=" * 70)
    print("OLS ADDITIVITY CHECK (OLS should be additive)")
    print("=" * 70)

    for name, nnls_total, ols_unique in [
        ("V1 brain", brain_nnls_total[:, 0], brain_ols_unique[:, 0]),
        ("V4 brain", brain_nnls_total[:, 1], brain_ols_unique[:, 1]),
        ("IT brain", brain_nnls_total[:, 2], brain_ols_unique[:, 2]),
        ("V1 GRU", gru_nnls_total[:, 0], gru_ols_unique[:, 0]),
        ("V4 GRU", gru_nnls_total[:, 1], gru_ols_unique[:, 1]),
        ("IT GRU", gru_nnls_total[:, 2], gru_ols_unique[:, 2]),
    ]:
        ols_sum = np.sum(ols_unique, axis=1)  # Should equal r2_full
        # If you have r2_full, check: mean(|r2_full - ols_sum|) should be tiny

        nesting_gap = np.mean(nnls_total - ols_sum)
        nesting_pct = (nesting_gap / np.mean(nnls_total)) * 100

        print(f"\n  {name}:")
        print(f"    Mean NNLS R²:      {np.mean(nnls_total):.4f}")
        print(f"    Mean OLS sum:      {np.mean(ols_sum):.4f}")
        print(f"    Nesting gap:       {nesting_gap:.4f} ({nesting_pct:.1f}% of NNLS)")
        print(f"    Interpretation:    {'Strong nesting' if nesting_pct > 20 else 'Weak nesting'}")


def report_nesting_strength(brain_nnls_total, brain_ols_unique, gru_nnls_total, gru_ols_unique):
    """
    Report semantic hierarchy nesting strength across ROIs.
    Nesting = (NNLS_mean - OLS_sum_mean) / NNLS_mean
    A positive value means NNLS variance exceeds OLS sum (hierarchy/nesting).
    """
    print("\n" + "=" * 70)
    print("SEMANTIC HIERARCHY NESTING (compression strength)")
    print("=" * 70)

    roi_labels = ["V1", "V4", "IT"]

    for source_name, nnls_array, ols_array in [
        ("brain", brain_nnls_total, brain_ols_unique),
        ("GRU", gru_nnls_total, gru_ols_unique),
    ]:
        print(f"\n  {source_name}:")
        for roi_idx, roi_name in enumerate(roi_labels):
            # Extract this ROI's data: [n_times]
            nnls_t = nnls_array[:, roi_idx]
            ols_u = ols_array[:, roi_idx, :]  # [n_times, n_comps]

            # Sum OLS unique variance across components per timepoint: [n_times]
            ols_sum = np.sum(ols_u, axis=1)

            # Compute nesting on MEANS (not per-timepoint)
            mean_nnls = np.mean(nnls_t)
            mean_ols_sum = np.mean(ols_sum)
            nesting_pct = ((mean_nnls - mean_ols_sum) / (mean_nnls + 1e-8)) * 100

            # Also report the max per-timepoint nesting for reference
            per_timepoint_nesting = (nnls_t - ols_sum) / (nnls_t + 1e-8)
            max_nesting_pct = np.max(per_timepoint_nesting) * 100

            print(f"    {roi_name}: nesting={nesting_pct:+.1f}% "
                  f"(max_per_timepoint={max_nesting_pct:+.1f}%)")



# Additivity

def decompose_single_rdm_nnls_unique_variance(rdm_t, model_rdms, model_names):
    """
    NNLS unique variance: delete each dimension, refit NNLS (non-additive but consistent).

    Returns unique_r2: [n_models]
    """
    from scipy.optimize import nnls

    y = extract_upper_triangle(rdm_t)
    X_raw = np.column_stack([extract_upper_triangle(model_rdms[i]) for i in range(model_rdms.shape[0])])

    # Z-score once
    y = (y - np.mean(y)) / (np.std(y) + 1e-8)
    X_full = (X_raw - np.mean(X_raw, axis=0, keepdims=True)) / \
             (np.std(X_raw, axis=0, keepdims=True) + 1e-8)

    # Full fit
    w_full, _ = nnls(X_full, y)
    y_pred_full = X_full @ w_full
    ss_res_full = np.sum((y - y_pred_full) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2_full = 1 - (ss_res_full / ss_tot) if ss_tot > 0 else 0.0

    unique_r2 = np.zeros(len(model_names))

    # Delete each dimension and refit NNLS (re-optimize under non-negativity)
    for k in range(len(model_names)):
        mask = np.arange(X_full.shape[1]) != k
        X_minus_k = X_full[:, mask]

        w_minus_k, _ = nnls(X_minus_k, y)
        y_pred_minus_k = X_minus_k @ w_minus_k
        ss_res_minus_k = np.sum((y - y_pred_minus_k) ** 2)
        r2_minus_k = 1 - (ss_res_minus_k / ss_tot) if ss_tot > 0 else 0.0

        unique_r2[k] = max(0, r2_full - r2_minus_k)

    return unique_r2


def decompose_rdm_movie_nnls_unique_variance(empirical_rdm_movie, model_rdms, model_names):
    """
    Compute NNLS unique variance timecourse for RDM movie (all timepoints).
    """
    n_times = empirical_rdm_movie.shape[0]
    n_comps = len(model_names)

    unique_r2_timecourse = np.zeros((n_times, n_comps))

    for t in range(n_times):
        u_r2 = decompose_single_rdm_nnls_unique_variance(
            empirical_rdm_movie[t],
            model_rdms,
            model_names
        )
        unique_r2_timecourse[t, :] = u_r2

    return unique_r2_timecourse


def plot_ols_vs_nnls_unique_variance(brain_ols, brain_nnls, gru_ols, gru_nnls,
                                     brain_times, gru_times, output_dir, model_names=None):
    """
    Compare OLS (additive) vs NNLS (consistent) unique variance on the SAME data source.

    Layout: 2 rows (brain, GRU) × 3 cols (V1, V4, IT)
    Each cell shows OLS vs NNLS overlaid.
    """
    if model_names is None:
        first_roi = list(brain_ols.keys())[0]
        n_comps = brain_ols[first_roi].shape[1]
        model_names = [f"Component {i}" for i in range(n_comps)]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    for roi_idx, roi in enumerate(["V1", "V4", "IT"]):
        # ---- BRAIN: OLS vs NNLS ----
        if roi in brain_ols and roi in brain_nnls:
            ols_sum = np.sum(brain_ols[roi], axis=1)
            nnls_sum = np.sum(brain_nnls[roi], axis=1)

            axes[0, roi_idx].plot(brain_times, ols_sum, label="OLS (additive)",
                                  linewidth=2.5, color='blue', alpha=0.8)
            axes[0, roi_idx].plot(brain_times, nnls_sum, label="NNLS (consistent)",
                                  linewidth=2.5, color='orange', alpha=0.8)
            axes[0, roi_idx].fill_between(brain_times, ols_sum, nnls_sum,
                                          alpha=0.2, color='gray', label='Nesting gap')
            axes[0, roi_idx].set_title(f"{roi} brain (OLS vs NNLS)", fontsize=11, fontweight='bold')
            axes[0, roi_idx].set_ylabel("Sum of Unique R²", fontsize=10)
            axes[0, roi_idx].legend(fontsize=9, loc='upper left')
            axes[0, roi_idx].grid(True, alpha=0.3)
            axes[0, roi_idx].axvline(0, color='gray', linestyle=':', linewidth=0.8)

        # ---- GRU: OLS vs NNLS ----
        if roi in gru_ols and roi in gru_nnls:
            ols_sum = np.sum(gru_ols[roi], axis=1)
            nnls_sum = np.sum(gru_nnls[roi], axis=1)

            axes[1, roi_idx].plot(gru_times, ols_sum, label="OLS (additive)",
                                  linewidth=2.5, color='blue', alpha=0.8)
            axes[1, roi_idx].plot(gru_times, nnls_sum, label="NNLS (consistent)",
                                  linewidth=2.5, color='orange', alpha=0.8)
            axes[1, roi_idx].fill_between(gru_times, ols_sum, nnls_sum,
                                          alpha=0.2, color='gray', label='Nesting gap')
            axes[1, roi_idx].set_title(f"{roi} GRU (OLS vs NNLS)", fontsize=11, fontweight='bold')
            axes[1, roi_idx].set_xlabel("Time (ms)", fontsize=10)
            axes[1, roi_idx].set_ylabel("Sum of Unique R²", fontsize=10)
            axes[1, roi_idx].legend(fontsize=9, loc='upper left')
            axes[1, roi_idx].grid(True, alpha=0.3)
            axes[1, roi_idx].axvline(0, color='gray', linestyle=':', linewidth=0.8)

    fig.suptitle("OLS (additive) vs NNLS (consistent): Same data, different methods",
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    out_path = os.path.join(output_dir, "ols_vs_nnls_unique_variance.png")
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print_progress(f"Saved OLS vs NNLS comparison -> {out_path}")


def compare_ols_vs_nnls_additivity(brain_full_r2_ols, brain_ols_unique, brain_nnls_unique,
                                   gru_full_r2_ols, gru_ols_unique, gru_nnls_unique):
    """
    Report additive properties of OLS vs NNLS.

    OLS unique variance should be ADDITIVE: sum(unique_R²) ≈ full_R² (>99% match)
    NNLS will not be additive (re-optimization under non-negativity introduces nesting).
    """
    print("\n" + "=" * 70)
    print("OLS ADDITIVITY CHECK (OLS unique variance should sum to full R²)")
    print("=" * 70)

    roi_labels = ["V1", "V4", "IT"]

    for source_name, full_r2_ols, ols_unique, nnls_unique in [
        ("brain", brain_full_r2_ols, brain_ols_unique, brain_nnls_unique),
        ("GRU", gru_full_r2_ols, gru_ols_unique, gru_nnls_unique),
    ]:
        print(f"\n  {source_name}:")
        for roi_idx, roi_name in enumerate(roi_labels):
            # OLS: full R² should equal sum of unique components
            r2_full = full_r2_ols[roi_name]  # [n_times]
            ols_u = ols_unique[roi_name]  # [n_times, n_comps]
            nnls_u = nnls_unique[roi_name]  # [n_times, n_comps]

            ols_sum = np.sum(ols_u, axis=1)  # [n_times]
            nnls_sum = np.sum(nnls_u, axis=1)  # [n_times]

            # OLS accounting: should be ~100%
            mean_full = np.mean(r2_full)
            mean_ols_sum = np.mean(ols_sum)
            mean_nnls_sum = np.mean(nnls_sum)

            ols_accounting = mean_ols_sum / (mean_full + 1e-8) * 100
            nnls_accounting = mean_nnls_sum / (mean_full + 1e-8) * 100

            print(f"    {roi_name}:")
            print(f"      Mean OLS full R²:      {mean_full:.4f}")
            print(f"      Mean OLS sum:          {mean_ols_sum:.4f}")
            print(f"      OLS accounting:        {ols_accounting:.1f}% (should be ~100% if additive)  ✅")
            print(f"      NNLS sum accounting:   {nnls_accounting:.1f}% (will be <100% due to re-optimization)")

            # Nesting indicator
            nesting_gap = mean_full - mean_nnls_sum
            nesting_pct = (nesting_gap / (mean_full + 1e-8)) * 100
            print(f"      Nesting strength:      {nesting_pct:.1f}% "
                  f"(NNLS captures {nnls_accounting:.0f}% of full model)")


def debug_ols_single_rdm(rdm_t, model_rdms, model_names, roi_name="DEBUG"):
    """Debug OLS z-scoring to find where accounting breaks."""
    from sklearn.linear_model import LinearRegression

    # Extract vectors
    rdm_t_vec = extract_upper_triangle(rdm_t)
    X_raw = np.column_stack([extract_upper_triangle(model_rdms[i]) for i in range(model_rdms.shape[0])])

    print(f"\n=== {roi_name} DEBUG ===")
    print(f"rdm_t_vec: shape={rdm_t_vec.shape}, mean={np.mean(rdm_t_vec):.4f}, std={np.std(rdm_t_vec):.4f}")
    print(f"X_raw: shape={X_raw.shape}, mean_col0={np.mean(X_raw[:, 0]):.4f}, std_col0={np.std(X_raw[:, 0]):.4f}")

    # Z-score once
    y = (rdm_t_vec - np.mean(rdm_t_vec)) / (np.std(rdm_t_vec) + 1e-8)
    X_full = (X_raw - np.mean(X_raw, axis=0, keepdims=True)) / \
             (np.std(X_raw, axis=0, keepdims=True) + 1e-8)

    print(f"After z-score:")
    print(f"  y: mean={np.mean(y):.6f}, std={np.std(y):.6f}")
    print(f"  X_full col0: mean={np.mean(X_full[:, 0]):.6f}, std={np.std(X_full[:, 0]):.6f}")

    # Fit full
    model_full = LinearRegression()
    model_full.fit(X_full, y)
    r2_full = model_full.score(X_full, y)

    unique_r2 = np.zeros(len(model_names))

    for k in range(len(model_names)):
        mask = np.arange(X_full.shape[1]) != k
        X_minus_k = X_full[:, mask]

        # Check if z-scored still
        if k == 0:
            print(f"  X_minus_k (after deleting col {k}): "
                  f"col0_mean={np.mean(X_minus_k[:, 0]):.6f}, col0_std={np.std(X_minus_k[:, 0]):.6f}")

        model_minus_k = LinearRegression()
        model_minus_k.fit(X_minus_k, y)
        r2_minus_k = model_minus_k.score(X_minus_k, y)

        unique_r2[k] = max(0, r2_full - r2_minus_k)

    print(f"r2_full={r2_full:.4f}")
    print(f"sum(unique_r2)={np.sum(unique_r2):.4f}")
    print(f"Accounting: {np.sum(unique_r2) / (r2_full + 1e-8) * 100:.1f}%")

    return unique_r2, r2_full

def main(args):

    # ---- Create run-specific output directory ----
    args.output_dir = os.path.join(args.output_base_dir, args.run_name)
    os.makedirs(args.output_dir, exist_ok=True)

    print_progress(f"RUN: {args.run_name}")
    print_progress(f"Output directory: {args.output_dir}")

    # ---- 1. Load data ----
    brain_paths = {roi: os.path.join(args.results_dir, fname)
                   for roi, fname in BRAIN_RDM_FILES.items()}
    gru_paths = parse_gru_rdm_files(args.gru_rdm_files, args.results_dir)

    print_progress(f"Brain RDMs: {brain_paths}")
    print_progress(f"GRU RDMs: {gru_paths}")

    data = load_all_data(brain_paths, gru_paths, args.meta_csv)

    # Use IT's category order as the canonical reference
    categories = data["brain"]["IT"]["categories"]
    brain_times = data["brain"]["IT"]["times"]
    gru_times = data["gru"]["IT"]["times"]

    for roi in ["V1", "V4", "IT"]:
        print(f"\n{roi} GRU categories ({len(data['gru'][roi]['categories'])}):")
        print(sorted(data['gru'][roi]['categories']))

    for roi in ["V1", "V4", "IT"]:
        print(f"\n{roi} brain categories ({len(data['brain'][roi]['categories'])}):")
        print(sorted(data['brain'][roi]['categories']))

    # ---- 2. Create model RDMs ----
    print_progress("=== Building model RDMs ===")
    model_dims = args.models if args.models is not None else MODEL_DIMENSIONS
    model_rdms = create_all_model_rdms(categories, data["meta_df"], model_dimensions=model_dims)
    model_rdms = normalize_rdms(model_rdms)
    if len(model_rdms) == 0:
        raise RuntimeError("No usable model RDMs were built — check --models / metadata CSV columns.")

    model_names = list(model_rdms.keys())
    model_rdms_array = np.array([model_rdms[name] for name in model_names])

    visualize_model_rdms(model_rdms, args.output_dir)
    plot_model_rdm_correlations(model_rdms, args.output_dir)

    for roi in ["V1", "V4", "IT"]:
        print(f"\n--- {roi} ---")
        analyze_dimension_variance(data['brain'][roi]['categories'], data['meta_df'], model_dims)

    # ---- 3. Decompose brain and GRU RDM movies ----
    print_progress("=== Decomposing brain RDMs ===")
    brain_decomp = {}
    for roi in ROI_ORDER:
        if roi not in data["brain"]:
            continue
        brain_decomp[roi] = decompose_rdm_movie(
            data["brain"][roi]["rdms"],
            model_rdms_array,
            model_names,
            roi_name=f"brain/{roi}"
        )

    print_progress("=== Decomposing GRU RDMs ===")
    gru_decomp = {}
    for roi in ROI_ORDER:
        if roi not in data["gru"]:
            continue
        gru_decomp[roi] = decompose_rdm_movie(
            data["gru"][roi]["rdms"],
            model_rdms_array,
            model_names,
            roi_name=f"GRU/{roi}"
        )

    # ✅ OLS unique variance (additive)
    print_progress("=== Computing unique variance (brain, OLS) ===")
    brain_unique_ols = {}
    brain_full_r2_ols = {}
    for roi in ROI_ORDER:
        if roi not in data["brain"]:
            continue
        u_r2, r2_full = decompose_rdm_movie_unique_variance(
            data["brain"][roi]["rdms"],
            model_rdms_array,
            model_names
        )
        brain_unique_ols[roi] = u_r2
        brain_full_r2_ols[roi] = r2_full

    print_progress("=== Computing unique variance (GRU, OLS) ===")
    gru_unique_ols = {}
    gru_full_r2_ols = {}
    for roi in ROI_ORDER:
        if roi not in data["gru"]:
            continue
        u_r2, r2_full = decompose_rdm_movie_unique_variance(
            data["gru"][roi]["rdms"],
            model_rdms_array,
            model_names
        )
        gru_unique_ols[roi] = u_r2
        gru_full_r2_ols[roi] = r2_full

    # DEBUG: Check first timepoint IT
    if "IT" in data["brain"]:
        debug_ols_single_rdm(data["brain"]["IT"]["rdms"][0], model_rdms_array, model_names, "IT brain T=0")
        debug_ols_single_rdm(data["gru"]["IT"]["rdms"][0], model_rdms_array, model_names, "IT GRU T=0")

    # ✅ NNLS unique variance (consistent, non-additive)
    print_progress("=== Computing unique variance (brain, NNLS) ===")
    brain_unique_nnls = {}
    for roi in ROI_ORDER:
        if roi not in data["brain"]:
            continue
        brain_unique_nnls[roi] = decompose_rdm_movie_nnls_unique_variance(
            data["brain"][roi]["rdms"],
            model_rdms_array,
            model_names
        )

    print_progress("=== Computing unique variance (GRU, NNLS) ===")
    gru_unique_nnls = {}
    for roi in ROI_ORDER:
        if roi not in data["gru"]:
            continue
        gru_unique_nnls[roi] = decompose_rdm_movie_nnls_unique_variance(
            data["gru"][roi]["rdms"],
            model_rdms_array,
            model_names
        )

    # ---- 4. Visualize ----
    print_progress("=== Generating plots ===")
    plot_component_emergence(brain_decomp, brain_times, args.output_dir, source_label="brain")
    plot_component_emergence(gru_decomp, gru_times, args.output_dir, source_label="gru")
    plot_variance_explained(brain_decomp, brain_times, args.output_dir, source_label="brain")
    plot_variance_explained(gru_decomp, gru_times, args.output_dir, source_label="gru")
    plot_brain_vs_gru_comparison(brain_decomp, gru_decomp, brain_times, gru_times, args.output_dir)

    # GLM — Unique Variance
    plot_unique_variance_emergence(brain_unique_ols, brain_times, args.output_dir, source_label="brain",
                                   model_names=model_names)
    plot_unique_variance_emergence(gru_unique_ols, gru_times, args.output_dir, source_label="gru",
                                   model_names=model_names)
    plot_unique_vs_total_variance(brain_unique_ols, brain_decomp, gru_unique_ols, gru_decomp,
                                  brain_times, gru_times, args.output_dir, model_names=model_names)

    print_progress("=== Generating unique variance grid plots ===")
    plot_unique_variance_grid(brain_unique_ols, brain_times, args.output_dir,
                              source_label="brain", model_names=model_names)
    plot_unique_variance_grid(gru_unique_ols, gru_times, args.output_dir,
                              source_label="gru", model_names=model_names)
    plot_unique_variance_brain_vs_gru_grid(brain_unique_ols, gru_unique_ols,
                                           brain_times, gru_times, args.output_dir,
                                           model_names=model_names)

    # ✅ OLS vs NNLS comparison
    print_progress("=== Comparing OLS vs NNLS unique variance ===")
    plot_ols_vs_nnls_unique_variance(brain_unique_ols, brain_unique_nnls,
                                     gru_unique_ols, gru_unique_nnls,
                                     brain_times, gru_times, args.output_dir,
                                     model_names=model_names)

    # ---- 5. Compare & report ----
    print_progress("=== Comparing brain vs GRU ===")
    comparison_df = compare_brain_vs_gru(brain_decomp, gru_decomp, brain_times, gru_times)
    generate_summary_report(comparison_df, args.output_dir)

    # ---- 6. Prepare arrays for verification ----
    print_progress("=== Comparing OLS vs NNLS accounting ===")
    compare_ols_vs_nnls_additivity(brain_full_r2_ols, brain_unique_ols, brain_unique_nnls,
                                   gru_full_r2_ols, gru_unique_ols, gru_unique_nnls)

    # ---- 6. Prepare arrays for verification ----
    brain_nnls_total = np.column_stack([brain_decomp[roi]["variance_explained"] for roi in ROI_ORDER])
    gru_nnls_total = np.column_stack([gru_decomp[roi]["variance_explained"] for roi in ROI_ORDER])
    brain_ols_unique = np.stack([brain_unique_ols[roi] for roi in ROI_ORDER], axis=1)
    gru_ols_unique = np.stack([gru_unique_ols[roi] for roi in ROI_ORDER], axis=1)
    brain_nnls_unique = np.stack([brain_unique_nnls[roi] for roi in ROI_ORDER], axis=1)
    gru_nnls_unique = np.stack([gru_unique_nnls[roi] for roi in ROI_ORDER], axis=1)
    # ---- 7. Verify OLS accounting ----
    verify_ols_accounting(brain_nnls_total, brain_ols_unique, gru_nnls_total, gru_ols_unique)
    report_nesting_strength(brain_nnls_total, brain_ols_unique, gru_nnls_total, gru_ols_unique)

    # ---- 8. Save raw results ----
    results_path = os.path.join(args.output_dir, "decomposition_results.pkl")
    with open(results_path, "wb") as f:
        pickle.dump({
            "brain_decomp": brain_decomp,
            "gru_decomp": gru_decomp,
            "brain_times": brain_times,
            "brain_unique_ols": brain_unique_ols,
            "brain_unique_nnls": brain_unique_nnls,
            "gru_unique_ols": gru_unique_ols,
            "gru_unique_nnls": gru_unique_nnls,
            "gru_times": gru_times,
            "model_rdms": model_rdms,
            "model_names": model_names,
            "comparison_df": comparison_df,
            "categories": categories,
        }, f)
    print_progress(f"Saved full results -> {results_path}")

    print_progress("Done.")

    # Save command-line args
    args_path = os.path.join(args.output_dir, "kietzmann_args.txt")
    with open(args_path, "w") as f:
        f.write(f"Run: {args.run_name}\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n\n")
        for key, val in vars(args).items():
            f.write(f"{key}: {val}\n")
    print_progress(f"Saved command-line args -> {args_path}")



if __name__ == "__main__":
    args = parse_args()
    main(args)