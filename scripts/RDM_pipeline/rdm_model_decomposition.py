"""
RDM Model Decomposition - Kietzmann et al. style analysis
Decomposes empirical RDM movies into interpretable component RDMs

This script loads RDMs from the same pickle files as rdm_movie.py,
then decomposes them into model components over time.

Usage:
    python rdm_model_decomposition.py \
        --rois V1 V4 IT \
        --output-dir ./decomposition_results
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pickle
import argparse
from scipy.optimize import nnls
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

# Import from your existing rdm_movie.py infrastructure
import sys

sys.path.insert(0, '/share/klab/danthes/rdaubert/GRU/scripts/Visualizations')
from rdm_sources import load_brain_rdm, load_gru_hidden_rdm
from semantic_groups import get_category_groups, GROUP_LABELS, GROUP_COLORS


class MonkeyFStimulusInfo:
    """Define monkeyF stimulus dimensions for model RDMs"""

    # TODO: Load from your actual stimulus_information.csv
    # For now, template showing the structure
    STIMULUS_MAP = {}

    @classmethod
    def from_csv(cls, csv_path):
        """Load from stimulus_information.csv"""
        df = pd.read_csv(csv_path)
        stimulus_map = {}
        for idx, row in df.iterrows():
            stimulus_map[idx] = {
                'category': row.get('category', ''),
                'animacy': row.get('animacy', ''),
                'name': row.get('name', ''),
            }
        return stimulus_map


# ================================================================ SETTINGS
RESULTS_DIR = "/share/klab/danthes/rdaubert/GRU/results/rdms"
META_CSV = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"

ROI_FILES = {
    "V1_loss_at_all_T": f"{RESULTS_DIR}/monkeyF_rnn_lfp_bigT_V1_GRU_averaged_rdms.pkl",
    "V4_loss_at_all_T": f"{RESULTS_DIR}/monkeyF_rnn_lfp_bigT_V4_GRU_averaged_rdms.pkl",
    "IT_loss_at_all_T": f"{RESULTS_DIR}/monkeyF_rnn_lfp_bigT_IT_GRU_averaged_rdms.pkl",
}


def rank_transform_rdm(rdm_square):
    """Rank-transform RDM to [0,1] for visualization consistency.

    Matches the convention in rdm_movie.py and Kietzmann et al. 2019.
    """
    condensed = squareform(rdm_square, checks=False)
    ranked = rankdata(condensed)
    ranked_normalized = (ranked - ranked.min()) / (ranked.max() - ranked.min() + 1e-12)
    return squareform(ranked_normalized, checks=False)


def load_rdm_source(pkl_path, source_name):
    """
    Load RDM data from pickle file using existing loaders.

    Args:
        pkl_path: path to pickle file
        source_name: name of the source (for logging)

    Returns:
        dict with 'rdms', 'times', 'categories' keys
    """
    if not Path(pkl_path).exists():
        raise FileNotFoundError(f"RDM file not found: {pkl_path}")

    # Use the same loaders as rdm_movie.py
    if "GRU" in source_name or "GRU" in pkl_path:
        print(f"  Using GRU loader for {source_name}")
        data = load_gru_hidden_rdm(pkl_path, source_name=source_name)
    else:
        print(f"  Using Brain loader for {source_name}")
        data = load_brain_rdm(pkl_path, source_name=source_name)

    return data


def create_binary_rdm(categories, dimension_values, positive_value=None):
    """
    Create binary RDM: same value = 0, different value = 1
    """
    # FIX: Handle Pandas Series, Numpy Arrays, or Lists
    if isinstance(dimension_values, (list, np.ndarray, pd.Series)):
        vals = np.array(dimension_values)
    elif isinstance(dimension_values, dict):
        vals = np.array([dimension_values.get(i, None) for i in range(len(categories))])
    else:
        # Fallback for other types
        vals = np.array(dimension_values)

    n_stim = len(categories)
    rdm = np.zeros((n_stim, n_stim))

    for i in range(n_stim):
        for j in range(n_stim):
            if positive_value is not None:
                # Binary: is this value the positive class?
                rdm[i, j] = 0 if (vals[i] == positive_value and vals[j] == positive_value) else 1
            else:
                # Binary: same vs different
                rdm[i, j] = 0 if vals[i] == vals[j] else 1

    return rdm


def create_model_rdms(categories, meta_df):
    """
    Create component RDMs by mapping category names to metadata.
    """
    models = {}
    n_stim = len(categories)

    # 1. Create a mapping from category_name -> metadata_value
    # We group by category and take the first occurrence of the metadata
    meta_map = meta_df.groupby('category').first().to_dict('index')

    # 2. Extract metadata for the specific categories present in the RDM
    # This ensures the order matches the RDM exactly
    animacy_vals = [meta_map.get(cat, {}).get('animacy', 'unknown') for cat in categories]
    cat_type_vals = [meta_map.get(cat, {}).get('category', 'unknown') for cat in categories]

    # Now use these aligned lists to create the RDMs
    # 1. ANIMACY
    models['animacy'] = create_binary_rdm(categories, animacy_vals, positive_value='animate')

    # 2. FACE
    models['face'] = create_binary_rdm(categories, cat_type_vals, positive_value='face')

    # 3. BODY
    models['body'] = create_binary_rdm(categories, cat_type_vals, positive_value='body')

    # 4. OBJECT
    models['object'] = create_binary_rdm(categories, cat_type_vals, positive_value='object')

    # 5. FACE vs BODY
    # Use the aligned cat_type_vals list
    face_body_rdm = np.zeros((n_stim, n_stim))
    for i in range(n_stim):
        for j in range(n_stim):
            cat_i = cat_type_vals[i]
            cat_j = cat_type_vals[j]
            if (cat_i in ['face', 'body']) and (cat_j in ['face', 'body']):
                face_body_rdm[i, j] = 0 if cat_i == cat_j else 1
            else:
                face_body_rdm[i, j] = 1
    models['face_vs_body'] = face_body_rdm

    return models


def normalize_rdms(model_rdms):
    """Normalize all model RDMs to [0, 1] range"""
    normalized = {}
    for name, rdm in model_rdms.items():
        rdm_min = rdm.min()
        rdm_max = rdm.max()
        if rdm_max > rdm_min:
            normalized[name] = (rdm - rdm_min) / (rdm_max - rdm_min)
        else:
            normalized[name] = rdm
    return normalized


def decompose_rdm_timeseries(empirical_rdm_movie, model_rdms, roi_name='IT'):
    """
    Decompose empirical RDM at each timepoint into weighted sum of models.
    Uses non-negative least squares (NNLS) fitting.

    Args:
        empirical_rdm_movie: [n_times, n_stim, n_stim] RDM movie
        model_rdms: dict of [n_stim, n_stim] model RDMs
        roi_name: for logging

    Returns:
        results: dict with weights, variance_explained, etc.
    """
    n_times = empirical_rdm_movie.shape[0]
    n_stim = empirical_rdm_movie.shape[1]
    model_names = sorted(model_rdms.keys())
    n_models = len(model_names)

    # Get upper triangle indices (avoid redundancy)
    triu_idx = np.triu_indices(n_stim, k=1)
    n_distances = len(triu_idx[0])

    # Stack model RDMs
    model_matrix = np.column_stack([
        model_rdms[name][triu_idx] for name in model_names
    ])

    # Standardize for fair comparison
    # Standardize the model matrix (the 4 components)
    scaler = StandardScaler()
    #model_matrix_scaled = scaler.fit_transform(model_matrix) !!!!!
    model_matrix_scaled = model_matrix

    # Storage
    weights_timecourse = []
    variance_explained = []
    residuals = []

    print(f"[{roi_name}] Decomposing {n_times} timepoints with {n_models} models...")

    for t in range(n_times):
        # Extract upper triangle of empirical RDM
        emp_rdm_vec = empirical_rdm_movie[t][triu_idx]

        # Standardize the empirical vector independently for this timepoint
        #emp_rdm_scaled = (emp_rdm_vec - np.mean(emp_rdm_vec)) / (np.std(emp_rdm_vec) + 1e-10)
        emp_rdm_scaled = emp_rdm_vec
        # Non-negative least squares fit
        weights, residual_sum = nnls(model_matrix_scaled, emp_rdm_scaled)

        # --- START OF FIX ---
        # Compute variance explained
        predicted = model_matrix_scaled @ weights
        ss_res = np.sum((emp_rdm_scaled - predicted) ** 2)
        ss_tot = np.sum(emp_rdm_scaled ** 2)
        var_exp = 1.0 - (ss_res / (ss_tot + 1e-10))  # <--- MAKE SURE THIS LINE EXISTS
        # --- END OF FIX ---

        weights_timecourse.append(weights)
        variance_explained.append(var_exp)  # Now var_exp is defined!
        residuals.append(residual_sum)  # Use residual_sum from nnls output

    return {
        'weights': np.array(weights_timecourse),  # [n_times, n_models]
        'variance_explained': np.array(variance_explained),  # [n_times]
        'residuals': np.array(residuals),
        'model_names': model_names,
        'roi_name': roi_name
    }


def plot_component_emergence(decomposition_results_dict, timepoints_ms,
                             output_dir='./decomposition_results',
                             figsize=(14, 10)):
    """
    Plot component emergence over time (Kietzmann Fig 1C style).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    roi_names = list(decomposition_results_dict.keys())
    model_names = decomposition_results_dict[roi_names[0]]['model_names']
    n_models = len(model_names)

    # Create figure with subplots for each model
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    axes = axes.flatten()

    colors = {'V1': 'black', 'V4': 'blue', 'IT': 'red',
              'V1_loss_at_all_T': 'black', 'V4_loss_at_all_T': 'blue', 'IT_loss_at_all_T': 'red'}

    for model_idx, model_name in enumerate(model_names):
        ax = axes[model_idx]

        # Plot timecourse for each ROI
        for roi_name in roi_names:
            results = decomposition_results_dict[roi_name]
            weights = results['weights']  # [n_times, n_models]
            component = weights[:, model_idx]

            color = colors.get(roi_name, 'gray')
            ax.plot(timepoints_ms, component, label=roi_name,
                    linewidth=2.5, color=color)
            ax.fill_between(timepoints_ms, component, alpha=0.15, color=color)

        ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Time from stimulus onset (ms)')
        ax.set_ylabel('Component weight')
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.3, linewidth=0.8)
        ax.axvline(x=0, color='k', linestyle='-', alpha=0.2, linewidth=0.8)
        ax.set_xlim([timepoints_ms[0], timepoints_ms[-1]])
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.2)

    plt.suptitle('RDM Component Emergence Across GRU Hidden States',
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()

    fig_path = output_dir / 'component_emergence.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {fig_path}")
    plt.close()

    return fig_path


def plot_variance_explained(decomposition_results_dict, timepoints_ms,
                            output_dir='./decomposition_results'):
    """
    Plot total variance explained by all components over time.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = {'V1': 'black', 'V4': 'blue', 'IT': 'red',
              'V1_loss_at_all_T': 'black', 'V4_loss_at_all_T': 'blue', 'IT_loss_at_all_T': 'red'}

    for roi_name, results in decomposition_results_dict.items():
        var_exp = results['variance_explained']
        color = colors.get(roi_name, 'gray')

        ax.plot(timepoints_ms, var_exp, label=roi_name,
                linewidth=2.5, color=color)
        ax.fill_between(timepoints_ms, var_exp, alpha=0.15, color=color)

    ax.set_xlabel('Time from stimulus onset (ms)', fontsize=11)
    ax.set_ylabel('Total variance explained', fontsize=11)
    ax.set_title('RDM Decomposition Fit Quality Over Time', fontsize=12, fontweight='bold')
    ax.set_xlim([timepoints_ms[0], timepoints_ms[-1]])
    ax.set_ylim([0, 1.0])
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.3, label='50% threshold')
    ax.axvline(x=0, color='k', linestyle='-', alpha=0.2, linewidth=0.8)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    fig_path = output_dir / 'variance_explained.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {fig_path}")
    plt.close()

    return fig_path


def plot_model_rdms(model_rdms, output_dir='./decomposition_results'):
    """
    Plot all model RDMs as heatmap grid.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_names = sorted(model_rdms.keys())
    n_models = len(model_names)

    n_cols = 3
    n_rows = int(np.ceil(n_models / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
    axes = axes.flatten()

    for idx, model_name in enumerate(model_names):
        ax = axes[idx]
        rdm = model_rdms[model_name]

        # Rank-transform for visualization
        rdm_ranked = rank_transform_rdm(rdm)

        im = ax.imshow(rdm_ranked, cmap='viridis', aspect='auto', vmin=0, vmax=1)
        ax.set_title(model_name, fontweight='bold')
        ax.set_xlabel('Stimulus')
        ax.set_ylabel('Stimulus')
        plt.colorbar(im, ax=ax, label='Dissimilarity')

    # Hide unused subplots
    for idx in range(len(model_names), len(axes)):
        axes[idx].axis('off')

    plt.suptitle('Model RDMs for Decomposition', fontsize=14, fontweight='bold')
    plt.tight_layout()

    fig_path = output_dir / 'model_rdms.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {fig_path}")
    plt.close()

    return fig_path


def print_summary_statistics(decomposition_results_dict, timepoints_ms):
    """Print summary statistics for each ROI"""
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)

    for roi_name, results in decomposition_results_dict.items():
        var_exp = results['variance_explained']
        print(f"\n{roi_name}:")
        print(f"  Mean variance explained: {var_exp.mean():.3f}")
        print(f"  Peak variance explained: {var_exp.max():.3f} at {timepoints_ms[var_exp.argmax()]:.0f}ms")

        # Component peaks
        weights = results['weights']
        print(f"\n  Component emergence peaks:")
        for model_idx, model_name in enumerate(results['model_names']):
            peak_weight = weights[:, model_idx].max()
            peak_time = timepoints_ms[weights[:, model_idx].argmax()]
            print(f"    {model_name:20s}: {peak_weight:.3f} at {peak_time:7.0f}ms")


def main():
    parser = argparse.ArgumentParser(
        description='Decompose RDM movies into component contributions (Kietzmann et al. style)'
    )
    parser.add_argument('--rois', type=str, nargs='+',
                        default=['V1_loss_at_all_T', 'V4_loss_at_all_T', 'IT_loss_at_all_T'],
                        help='List of ROI source names to analyze')
    parser.add_argument('--output-dir', type=str, default='./decomposition_results',
                        help='Output directory for results')
    parser.add_argument('--meta-csv', type=str, default=META_CSV,
                        help='Path to stimulus metadata CSV')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load stimulus metadata
    print("Loading stimulus metadata...")
    meta_df = pd.read_csv(args.meta_csv)
    print(f"  Loaded {len(meta_df)} stimuli")

    # Load and decompose RDM movies for each ROI
    print("\n" + "=" * 70)
    print("Loading RDM movies and decomposing...")
    print("=" * 70)

    decomposition_results = {}
    timepoints_ms = None

    for roi_source_name in args.rois:
        if roi_source_name not in ROI_FILES:
            print(f"⚠ {roi_source_name} not in ROI_FILES, skipping")
            continue

        pkl_path = ROI_FILES[roi_source_name]

        if not Path(pkl_path).exists():
            print(f"⚠ {pkl_path} not found, skipping {roi_source_name}")
            continue

        print(f"\n{roi_source_name}:")
        try:
            # Load RDM data
            rdm_data = load_rdm_source(pkl_path, roi_source_name)
            rdm_movie = rdm_data['rdms']  # [n_times, n_stim, n_stim]
            times = rdm_data['times']
            categories = rdm_data['categories']

            print(f"  RDM movie shape: {rdm_movie.shape}")
            print(f"  Time range: {times[0]:.1f} to {times[-1]:.1f} ms")
            print(f"  n_categories: {len(categories)}")

            # Store timepoints from first ROI
            if timepoints_ms is None:
                timepoints_ms = times.copy()

            print(f"First 5 categories from pkl: {categories[:5]}")
            print(f"First 5 categories from CSV: {meta_df['category'].values[:5]}")

            # Create model RDMs
            print(f"  Creating model RDMs...")
            model_rdms = create_model_rdms(categories, meta_df)
            model_rdms = normalize_rdms(model_rdms)
            print(f"    Created {len(model_rdms)} model RDMs: {list(model_rdms.keys())}")

            # Decompose
            print(f"  Decomposing RDM timeseries...")
            results = decompose_rdm_timeseries(rdm_movie, model_rdms, roi_source_name)
            decomposition_results[roi_source_name] = results
            print(f"  ✓ Done")

        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()
            continue

    if not decomposition_results:
        raise RuntimeError("No RDM movies loaded!")

    # If timepoints not set, generate them
    if timepoints_ms is None:
        n_times = list(decomposition_results.values())[0]['weights'].shape[0]
        timepoints_ms = np.linspace(-100, 400, n_times)

    # Plotting
    print("\n" + "=" * 70)
    print("Generating visualizations...")
    print("=" * 70)

    # Plot model RDMs (same for all ROIs, so do once)
    if decomposition_results:
        first_roi = list(decomposition_results.keys())[0]
        # Recreate models for visualization
        meta_df = pd.read_csv(args.meta_csv)
        categories = list(decomposition_results.values())[0]['roi_name']
        # Actually, we don't have categories easily available here - skip this for now
        # plot_model_rdms(model_rdms, output_dir)

    plot_component_emergence(decomposition_results, timepoints_ms, output_dir)
    plot_variance_explained(decomposition_results, timepoints_ms, output_dir)

    # Save results
    results_pkl = output_dir / 'decomposition_results.pkl'
    with open(results_pkl, 'wb') as f:
        pickle.dump({
            'decomposition_results': decomposition_results,
            'timepoints_ms': timepoints_ms,
        }, f)
    print(f"\n✓ Saved results: {results_pkl}")

    # Print summary
    print_summary_statistics(decomposition_results, timepoints_ms)

    print(f"\n✓ Analysis complete! Results saved to {output_dir}/")


if __name__ == '__main__':
    main()