'''import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt

# Load results
with open('/share/klab/danthes/rdaubert/GRU/results/kietzmann_decomposition/decomposition_results.pkl', 'rb') as f:
    results = pickle.load(f)

gru_unique = results['gru_unique']
brain_unique = results['brain_unique']
gru_decomp = results['gru_decomp']
brain_decomp = results['brain_decomp']

print("=" * 100)
print("EXACT UNIQUE VARIANCE ANALYSIS")
print("=" * 100)

roi_names = ['V1', 'V4', 'IT']

for roi in roi_names:
    print(f"\n{'=' * 100}")
    print(f"ROI: {roi}")
    print(f"{'=' * 100}")

    # Get GRU data
    gru_unique_r2 = gru_unique[roi]['unique_r2']  # shape: (n_times, 12)
    gru_total_r2 = gru_unique[roi]['total_r2']  # shape: (n_times,)
    gru_r2_nnls = gru_decomp[roi]['variance_explained']  # NNLS total R²
    model_names = gru_unique[roi]['model_names']

    # Find peak
    peak_idx = np.argmax(gru_r2_nnls)

    print(f"\nPeak at timepoint {peak_idx}")
    print(f"NNLS Total R²:    {gru_r2_nnls[peak_idx]:.4f}")
    print(f"Unique total R²:  {gru_total_r2[peak_idx]:.4f}")

    unique_at_peak = gru_unique_r2[peak_idx]  # shape: (12,)
    sum_unique = np.sum(unique_at_peak)

    print(f"Sum of unique R²: {sum_unique:.4f}")
    print(f"\nDetailed breakdown:")
    print(f"{'Dimension':<15} {'Unique R²':>12} {'% of Total':>12} {'Cumulative %':>15}")
    print("-" * 55)

    # Sort by unique R²
    sort_idx = np.argsort(unique_at_peak)[::-1]
    cumsum = 0

    for i in sort_idx:
        unique_val = unique_at_peak[i]
        pct_of_total = (unique_val / gru_total_r2[peak_idx]) * 100 if gru_total_r2[peak_idx] > 0 else 0
        cumsum += unique_val
        cumsum_pct = (cumsum / gru_total_r2[peak_idx]) * 100 if gru_total_r2[peak_idx] > 0 else 0

        print(f"{model_names[i]:<15} {unique_val:>12.6f} {pct_of_total:>11.1f}% {cumsum_pct:>14.1f}%")

    # Accounting
    print("\n" + "-" * 55)
    print("ACCOUNTING CHECK:")
    print(f"Sum of unique R²:         {sum_unique:.4f}")
    print(f"Total R² (from unique):   {gru_total_r2[peak_idx]:.4f}")
    print(f"Match? {np.isclose(sum_unique, gru_total_r2[peak_idx])}")

    if not np.isclose(sum_unique, gru_total_r2[peak_idx]):
        diff = gru_total_r2[peak_idx] - sum_unique
        print(f"⚠ DISCREPANCY: {diff:.6f}")
        print(f"  This means: unique R² dimensions don't sum to total R²!")
        print(f"  This is IMPOSSIBLE if accounting is correct.")

    # Check: how many dimensions explain 80% of variance?
    cumsum = 0
    n_dims_80pct = 0
    for unique_val in sorted(unique_at_peak)[::-1]:
        cumsum += unique_val
        n_dims_80pct += 1
        if cumsum >= gru_total_r2[peak_idx] * 0.80:
            break

    print(f"\nDimensions needed to explain 80% of R²: {n_dims_80pct} / 12")

    # Now compare brain vs GRU
    print("\n" + "=" * 100)
    print(f"BRAIN vs GRU COMPARISON for {roi}")
    print("=" * 100)

    brain_unique_r2 = brain_unique[roi]['unique_r2']
    brain_total_r2 = brain_unique[roi]['total_r2']
    brain_r2_nnls = brain_decomp[roi]['variance_explained']

    brain_peak_idx = np.argmax(brain_r2_nnls)

    print(f"\nBrain peak at {brain_peak_idx}, GRU peak at {peak_idx}")
    print(f"Brain NNLS R²: {brain_r2_nnls[brain_peak_idx]:.4f}")
    print(f"GRU NNLS R²:   {gru_r2_nnls[peak_idx]:.4f}")

    brain_unique_at_peak = brain_unique_r2[brain_peak_idx]

    print(f"\n{'Dimension':<15} {'Brain Unique':>15} {'GRU Unique':>15} {'Ratio (GRU/Brain)':>18}")
    print("-" * 65)

    for i in sort_idx:
        brain_u = brain_unique_at_peak[i]
        gru_u = unique_at_peak[i]
        ratio = gru_u / (brain_u + 1e-8)

        print(f"{model_names[i]:<15} {brain_u:>15.6f} {gru_u:>15.6f} {ratio:>18.2f}x")

# ============================================================================
# VISUALIZATION: Unique variance per dimension
# ============================================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for roi_idx, roi in enumerate(roi_names):
    ax = axes[roi_idx]

    gru_unique_r2 = gru_unique[roi]['unique_r2']
    gru_r2_nnls = gru_decomp[roi]['variance_explained']
    model_names = gru_unique[roi]['model_names']

    peak_idx = np.argmax(gru_r2_nnls)
    unique_at_peak = gru_unique_r2[peak_idx]

    # Sort
    sort_idx = np.argsort(unique_at_peak)[::-1]
    unique_sorted = unique_at_peak[sort_idx]
    names_sorted = [model_names[i] for i in sort_idx]

    colors = plt.cm.RdYlBu_r(unique_sorted / np.max(unique_sorted + 1e-8))

    ax.barh(range(len(names_sorted)), unique_sorted, color=colors)
    ax.set_yticks(range(len(names_sorted)))
    ax.set_yticklabels(names_sorted, fontsize=9)
    ax.set_xlabel('Unique R²', fontsize=10)
    ax.set_title(f'{roi}\nTotal R²={gru_r2_nnls[peak_idx]:.4f}, Sum of Unique={np.sum(unique_sorted):.4f}',
                 fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('/share/klab/danthes/rdaubert/GRU/results/kietzmann_decomposition/exact_unique_variance.png',
            dpi=150, bbox_inches='tight')
print(f"\n✓ Saved visualization")
plt.show()

# ============================================================================
# TIMECOURSE: How unique variance evolves
# ============================================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

from matplotlib import cm as mpl_cm

for roi_idx, roi in enumerate(roi_names):
    ax = axes[roi_idx]

    gru_unique_r2 = gru_unique[roi]['unique_r2']  # (n_times, 12)
    gru_total_r2 = gru_unique[roi]['total_r2']
    gru_r2_nnls = gru_decomp[roi]['variance_explained']
    model_names = gru_unique[roi]['model_names']

    # Get top 5 dimensions by peak unique R²
    peak_idx = np.argmax(gru_r2_nnls)
    unique_at_peak = gru_unique_r2[peak_idx]
    top_5_idx = np.argsort(unique_at_peak)[-5:][::-1]

    # Plot timecourses
    colors_map = mpl_cm.get_cmap('tab10')
    for plot_idx, dim_idx in enumerate(top_5_idx):
        ax.plot(results['gru_times'], gru_unique_r2[:, dim_idx],
                label=model_names[dim_idx], linewidth=2, color=colors_map(plot_idx))

    # Plot total R²
    ax.plot(results['gru_times'], gru_total_r2, 'k--', linewidth=2.5,
            label='Total R² (sum of all unique)', alpha=0.8)
    ax.plot(results['gru_times'], gru_r2_nnls, 'r-', linewidth=2.5,
            label='NNLS R² (expected)', alpha=0.8)

    ax.set_xlabel('Time (ms)', fontsize=10)
    ax.set_ylabel('R²', fontsize=10)
    ax.set_title(f'{roi} - Unique Variance Timecourse', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, loc='best')
    ax.grid(alpha=0.3)
    ax.set_ylim([0, max(gru_r2_nnls) * 1.1])

plt.tight_layout()
plt.savefig('/share/klab/danthes/rdaubert/GRU/results/kietzmann_decomposition/unique_variance_timecourse.png',
            dpi=150, bbox_inches='tight')
print(f"✓ Saved timecourse visualization")
plt.show()

# ============================================================================
# CREATE SUMMARY TABLE
# ============================================================================

print("\n" + "=" * 100)
print("SUMMARY: WHAT'S HAPPENING WITH UNIQUE VARIANCE?")
print("=" * 100)

summary_table = []

for roi in roi_names:
    gru_unique_r2 = gru_unique[roi]['unique_r2']
    gru_total_r2 = gru_unique[roi]['total_r2']
    gru_r2_nnls = gru_decomp[roi]['variance_explained']

    peak_idx = np.argmax(gru_r2_nnls)
    unique_at_peak = gru_unique_r2[peak_idx]

    max_unique = np.max(unique_at_peak)
    sum_unique = np.sum(unique_at_peak)
    total = gru_total_r2[peak_idx]

    summary_table.append({
        'ROI': roi,
        'Total R²': f"{total:.4f}",
        'Max Unique': f"{max_unique:.6f}",
        'Sum Unique': f"{sum_unique:.4f}",
        'Match': f"{np.isclose(sum_unique, total)}",
        'Max/Total %': f"{(max_unique / total) * 100:.2f}%"
    })

df = pd.DataFrame(summary_table)
print("\n" + df.to_string(index=False)'''

import numpy as np
import pickle

with open('/share/klab/danthes/rdaubert/GRU/results/kietzmann_decomposition/decomposition_results.pkl', 'rb') as f:
    results = pickle.load(f)

gru_unique = results['gru_unique']
gru_decomp = results['gru_decomp']

for roi in ['V1', 'V4', 'IT']:
    unique_r2 = gru_unique[roi]['unique_r2']  # (n_times, 12)
    total_r2 = gru_unique[roi]['total_r2']  # (n_times,)
    nnls_r2 = gru_decomp[roi]['variance_explained']  # (n_times,)

    print(f"\n{roi}:")
    print(f"  NNLS R² at peak: {np.max(nnls_r2):.4f}")
    print(f"  Total R² at peak: {np.max(total_r2):.4f}")
    print(f"  Sum unique R² at peak: {np.sum(unique_r2[np.argmax(nnls_r2)], axis=0):.4f}")

    # They should all be the same!
    peak_idx = np.argmax(nnls_r2)
    print(f"  Match? {np.isclose(np.sum(unique_r2[peak_idx]), total_r2[peak_idx])}")

results_file = '/share/klab/danthes/rdaubert/GRU/results/kietzmann_decomposition/decomposition_results.pkl'
with open(results_file, 'rb') as f:
    results = pickle.load(f)

for roi in ['V1', 'V4', 'IT']:
    unique_r2 = ...  # from your newly computed values
    total_r2 = ...

    peak_idx = np.argmax(total_r2)
    sum_unique = np.sum(unique_r2[peak_idx])
    total = total_r2[peak_idx]

    print(f"{roi}: sum={sum_unique:.4f}, total={total:.4f}, " +
          f"match={np.isclose(sum_unique, total)}")
