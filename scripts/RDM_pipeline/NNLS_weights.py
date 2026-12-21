import numpy as np
import pickle
import matplotlib.pyplot as plt

# Load results
results_file = '/share/klab/danthes/rdaubert/GRU/results/kietzmann_decomposition/decomposition_results.pkl'
with open(results_file, 'rb') as f:
    results = pickle.load(f)

# Extract data
gru_decomp = results['gru_decomp']
brain_decomp = results['brain_decomp']
gru_times = results['gru_times']

# ============================================================================
# ANALYSIS: Weight distribution across ROIs
# ============================================================================

roi_names = ['V1', 'V4', 'IT']
print("=" * 80)
print("NNLS WEIGHT DISTRIBUTION ANALYSIS: HIERARCHICAL vs DISTRIBUTED")
print("=" * 80)

results_summary = {}

for roi in roi_names:
    print(f"\n{'=' * 80}")
    print(f"ROI: {roi}")
    print(f"{'=' * 80}")

    # Extract GRU data
    weights = gru_decomp[roi]['weights']  # shape: (n_times, 12)
    variance_explained = gru_decomp[roi]['variance_explained']  # shape: (n_times,)
    model_names = gru_decomp[roi]['model_names']  # list of 12 dimension names

    # Find peak R² timepoint
    peak_idx = np.argmax(variance_explained)
    peak_r2 = variance_explained[peak_idx]
    peak_time = gru_times[peak_idx]

    # Get weights at peak
    weights_at_peak = weights[peak_idx]  # shape: (12,)

    # Print weights
    print(f"\nPeak R²: {peak_r2:.4f} at {peak_time:.0f}ms (timepoint {peak_idx})")
    print(f"\nWeights at peak:")
    print(f"{'Dimension':<15} {'Weight':>10}")
    print("-" * 25)
    for dim_name, w in zip(model_names, weights_at_peak):
        print(f"{dim_name:<15} {w:>10.4f}")

    # Statistics
    print("\n" + "-" * 80)
    print("STATISTICS")
    print("-" * 80)

    # Nonzero weights
    weights_nonzero = weights_at_peak[weights_at_peak > 0.001]
    n_nonzero = len(weights_nonzero)

    mean_weight = np.mean(weights_at_peak)
    max_weight = np.max(weights_at_peak)
    min_nonzero = np.min(weights_nonzero) if len(weights_nonzero) > 0 else 0
    std_weight = np.std(weights_at_peak)

    ratio_max_mean = max_weight / (mean_weight + 1e-8)

    print(f"Mean weight:              {mean_weight:.4f}")
    print(f"Max weight:               {max_weight:.4f}")
    print(f"Min (non-zero):           {min_nonzero:.4f}")
    print(f"Std dev:                  {std_weight:.4f}")
    print(f"Number of non-zero dims:  {n_nonzero} / 12")
    print(f"\nRatio (max/mean):         {ratio_max_mean:.2f}x")

    # Interpretation
    print("\n" + "-" * 80)
    print("INTERPRETATION")
    print("-" * 80)

    if 2.0 <= ratio_max_mean <= 5.0:
        interpretation = "DISTRIBUTED"
        symbol = "✓"
    elif ratio_max_mean > 10.0:
        interpretation = "HIERARCHICAL"
        symbol = "✓"
    else:
        interpretation = "INTERMEDIATE"
        symbol = "⚠"

    print(f"{symbol} {interpretation} REPRESENTATION")

    if interpretation == "DISTRIBUTED":
        print("  All dimensions contribute roughly equally.")
        print("  No single dimension dominates.")
        print("  → IT encodes a BLEND of semantic features")
    elif interpretation == "HIERARCHICAL":
        print(f"  Dominated by dimension: {model_names[np.argmax(weights_at_peak)]}")
        print(
            f"  Weight ratio: {max_weight:.4f} / {np.sort(weights_at_peak)[-2]:.4f} = {max_weight / np.sort(weights_at_peak)[-2]:.1f}x")
        print("  → IT organized around primary categories")
    else:
        print(f"  Some concentration but not dominant.")
        print("  Moderate hierarchy with some distributed features.")

    # Store for comparison plot
    results_summary[roi] = {
        'weights_at_peak': weights_at_peak,
        'peak_idx': peak_idx,
        'peak_time': peak_time,
        'peak_r2': peak_r2,
        'ratio': ratio_max_mean,
        'mean': mean_weight,
        'model_names': model_names
    }

# ============================================================================
# VISUALIZATION: Compare weight distributions across ROIs
# ============================================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for idx, roi in enumerate(roi_names):
    ax = axes[idx]

    data = results_summary[roi]
    weights = data['weights_at_peak']
    names = data['model_names']
    ratio = data['ratio']

    # Sort by weight for clarity
    sort_idx = np.argsort(weights)[::-1]
    weights_sorted = weights[sort_idx]
    names_sorted = [names[i] for i in sort_idx]

    # Color by magnitude
    colors = plt.cm.RdYlBu_r(weights_sorted / np.max(weights_sorted))

    ax.barh(range(len(names_sorted)), weights_sorted, color=colors)
    ax.set_yticks(range(len(names_sorted)))
    ax.set_yticklabels(names_sorted, fontsize=9)
    ax.set_xlabel('NNLS Weight', fontsize=10)
    ax.set_title(f'{roi}\nPeak R²={data["peak_r2"]:.3f}, max/mean={ratio:.2f}x', fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

    # Add mean line
    ax.axvline(data['mean'], color='red', linestyle='--', linewidth=2, label=f'Mean={data["mean"]:.4f}')
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('/share/klab/danthes/rdaubert/GRU/results/kietzmann_decomposition/weight_distribution_analysis.png',
            dpi=150, bbox_inches='tight')
print(f"\n✓ Saved visualization → weight_distribution_analysis.png")
plt.show()

# ============================================================================
# TIMECOURSE ANALYSIS: How do weights evolve?
# ============================================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for idx, roi in enumerate(roi_names):
    ax = axes[idx]

    weights = gru_decomp[roi]['weights']  # (n_times, 12)
    model_names = gru_decomp[roi]['model_names']
    variance_explained = gru_decomp[roi]['variance_explained']

    times = gru_times

    # Plot top 5 dimensions by peak weight
    peak_idx = np.argmax(variance_explained)
    peak_weights = weights[peak_idx]
    top_5_idx = np.argsort(peak_weights)[-5:][::-1]

    for i in top_5_idx:
        ax.plot(times, weights[:, i], label=model_names[i], linewidth=2)

    ax.set_xlabel('Time (ms)', fontsize=10)
    ax.set_ylabel('NNLS Weight', fontsize=10)
    ax.set_title(f'{roi} - Top 5 Dimensions', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, loc='best')
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/share/klab/danthes/rdaubert/GRU/results/kietzmann_decomposition/weight_timecourse_top5.png', dpi=150,
            bbox_inches='tight')
print(f"✓ Saved visualization → weight_timecourse_top5.png")
plt.show()

# ============================================================================
# SUMMARY TABLE
# ============================================================================

print("\n" + "=" * 80)
print("SUMMARY TABLE: DISTRIBUTION METRICS ACROSS ROIS")
print("=" * 80)

summary_data = []
for roi in roi_names:
    data = results_summary[roi]
    summary_data.append({
        'ROI': roi,
        'Peak R²': f"{data['peak_r2']:.4f}",
        'Peak Time': f"{data['peak_time']:.0f}ms",
        'Mean Weight': f"{data['mean']:.4f}",
        'Max Weight': f"{np.max(data['weights_at_peak']):.4f}",
        'Max/Mean': f"{data['ratio']:.2f}x",
        'Type': 'DISTRIBUTED' if 2 <= data['ratio'] <= 5 else ('HIERARCHICAL' if data['ratio'] > 10 else 'INTERMEDIATE')
    })

import pandas as pd

df_summary = pd.DataFrame(summary_data)
print(df_summary.to_string(index=False))

# Save CSV
df_summary.to_csv('/share/klab/danthes/rdaubert/GRU/results/kietzmann_decomposition/weight_distribution_summary.csv',
                  index=False)
print(f"\n✓ Saved summary → weight_distribution_summary.csv")