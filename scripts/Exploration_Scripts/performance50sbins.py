import numpy as np
import glob
from os import path
import pickle as pkl
import matplotlib.pyplot as plt
import os
import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================

# Format: 'model_label': 'model_prefix'
# Script auto-builds: {prefix}_V1, {prefix}_V4, {prefix}_IT
MODELS = {
    'loss_at_all_T (-50-0ms)':   'monkeyF_rnn_lfp_-50-0_loss_at_all_TS',
    'loss_at_all_T (0-50ms)':    'monkeyF_rnn_lfp_0-50_loss_at_all_TS',
    'loss_at_all_T (50-100ms)':  'monkeyF_rnn_lfp_50-100_loss_at_all_TS',
    'loss_at_all_T (100-150ms)': 'monkeyF_rnn_lfp_100-150_loss_at_all_TS',
    'loss_at_all_T (150-200ms)': 'monkeyF_rnn_lfp_150-200_loss_at_all_TS',
    'loss_at_all_T (200-250ms)': 'monkeyF_rnn_lfp_200-250_loss_at_all_TS',
    'loss_at_all_T (250-300ms)': 'monkeyF_rnn_lfp_250-300_loss_at_all_TS',
    'loss_at_all_T (300-350ms)': 'monkeyF_rnn_lfp_300-350_loss_at_all_TS',
}
ROIS = ['IT']
ROOT = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/phases"
output_dir = "/share/klab/danthes/rdaubert/GRU/results/model_performance/50sunits"
os.makedirs(output_dir, exist_ok=True)

# Colors for visualization (one per phase model)
MODEL_COLORS = {
    'loss_at_all_T (-50-0ms)':   '#1f77b4',  # blue
    'loss_at_all_T (0-50ms)':    '#ff7f0e',  # orange
    'loss_at_all_T (50-100ms)':  '#2ca02c',  # green
    'loss_at_all_T (100-150ms)': '#d62728',  # red
    'loss_at_all_T (150-200ms)': '#9467bd',  # purple
    'loss_at_all_T (200-250ms)': '#8c564b',  # brown
    'loss_at_all_T (250-300ms)': '#e377c2',  # pink
    'loss_at_all_T (300-350ms)': '#17becf',  # cyan
}

# ============================================================================
# 1. DATA LOADING (Gathering Results)
# ============================================================================

print("=" * 80)
print("STARTING MODEL DATA LOADING...")
print("=" * 80)

data = {}  # data[model_label][roi] = {times, accs, peak_val_acc}

for model_label, model_prefix in MODELS.items():
    print(f"\n--- Loading: {model_label} ---")
    data[model_label] = {}

    for roi in ROIS:
        full_dir_name = f"{model_prefix}_{roi}"
        roi_path = path.join(ROOT, full_dir_name)
        pkl_files = glob.glob(f"{roi_path}/*.pkl")

        if not pkl_files:
            print(f"  ✗ {roi}: No results found in {full_dir_name}")
            continue

        try:
            with open(pkl_files[0], "rb") as f:
                results = pkl.load(f)

            # Core metrics loaded from results:
            accs = np.asarray(results["balanced_accuracy"])  # [n_times] scalar per timepoint
            times = np.asarray(results["times"])
            peak_val_acc = results.get("peak_validation_accuracy", np.nan)
            accuracies_per_fold = np.asarray(results.get("accuracies_per_fold", None))

            data[model_label][roi] = {
                'times': times,
                'accs': accs,
                'peak_val_acc': peak_val_acc,
                'accuracies_per_fold': accuracies_per_fold,
            }
            print(f"  ✓ {roi}: Peak Test BA = {accs.max():.4f}, Peak Val Acc = {peak_val_acc:.4f}")

        except Exception as e:
            print(f"  ✗ {roi}: Failed to load data for {full_dir_name}. Error: {e}")

# ============================================================================
# 2. STATISTICAL COMPUTATION (Generating Comparison Metrics)
# ============================================================================

print("\n" + "=" * 80)
print("COMPUTING FINAL STATISTICS")
print("=" * 80)

results_table = []

for model_label in MODELS.keys():
    if model_label not in data:
        continue

    for roi in ROIS:
        if roi not in data[model_label]:
            continue

        accs = data[model_label][roi]['accs']
        times = data[model_label][roi]['times']
        peak_val_acc = data[model_label][roi]['peak_val_acc']

        # --- CORE COMPARISON METRICS ---
        peak_acc = accs.max()
        peak_time = times[accs.argmax()]
        mean_acc = accs.mean()

        results_table.append({
            'Model': model_label,
            'ROI': roi,
            'Peak Test BA': peak_acc,
            'Peak Test Time (ms)': peak_time,
            'Mean Test BA': mean_acc,
            'Peak Validation Acc': peak_val_acc,
        })
        # --------------------------------

results_df = pd.DataFrame(results_table)

if len(results_df) == 0:
    print("\n✗ ABORTING: No data loaded to perform comparison.")
    exit(1)

# Save Comprehensive Comparison Table (CSV)
csv_path = path.join(output_dir, 'comparison_stats.csv')
results_df.to_csv(csv_path, index=False)
print(f"\n✓ SAVED: Comprehensive Comparison Table to {csv_path}")

# ============================================================================
# 3. ANALYTICAL COMPARISONS (Printing Differences)
# ============================================================================

print("\n" + "=" * 80)
print("--- ANALYTICAL COMPARISON: VALIDATION VS TEST ACCURACY ---")
print("=" * 80)
# Shows how well the model generalized (Test Acc vs Val Acc)
for model_label in MODELS.keys():
    model_data = results_df[results_df['Model'] == model_label]
    for roi in ROIS:
        roi_data = model_data[model_data['ROI'] == roi]
        if len(roi_data) > 0:
            val_acc = roi_data['Peak Validation Acc'].values[0]
            test_acc = roi_data['Peak Test BA'].values[0]
            diff = test_acc - val_acc
            print(f"  {model_label} / {roi}: Val={val_acc:.4f} | Test={test_acc:.4f} | Diff={diff:+.4f}")

print("\n" + "=" * 80)
print("--- ANALYTICAL COMPARISON: PAIRWISE TEST ACCURACY DIFFERENCES ---")
print("=" * 80)
# Shows which models are superior to others for a given ROI
model_list = list(MODELS.keys())
for i, model1 in enumerate(model_list):
    for model2 in model_list[i + 1:]:
        print(f"\n[Comparing: {model1} vs {model2}]")
        for roi in ROIS:
            data1 = results_df[(results_df['Model'] == model1) & (results_df['ROI'] == roi)]
            data2 = results_df[(results_df['Model'] == model2) & (results_df['ROI'] == roi)]

            if len(data1) > 0 and len(data2) > 0:
                diff = data1['Peak Test BA'].values[0] - data2['Peak Test BA'].values[0]
                print(f"  {roi}: {model1} - {model2} = {diff:+.4f}")

# ============================================================================
# 4. VISUAL COMPARISONS (Plotting)
# ============================================================================

print("\n" + "=" * 80)
print("GENERATING VISUAL COMPARISONS (SAVING PNGS)")
print("=" * 80)

n_rois = len(ROIS)

# --- PLOT 1: Curves (Comparing temporal dynamics) ---
print("Generating Plot 1: Curves Comparison...")
fig, axes = plt.subplots(1, n_rois, figsize=(6 * n_rois, 5))
if n_rois == 1:
    axes = [axes]
# Logic to set unified Y-axis limits is maintained for fair comparison
all_accs_all_rois = []
for roi in ROIS:
    for model_label in MODELS.keys():
        if model_label in data and roi in data[model_label]:
            all_accs_all_rois.append(data[model_label][roi]['accs'])

shared_y_min, shared_y_max = 0, 1
if all_accs_all_rois:
    all_accs_flat = np.concatenate(all_accs_all_rois)
    shared_y_min = max(0, all_accs_flat.min() - 0.05)
    shared_y_max = min(1.0, all_accs_flat.max() + 0.05)

for ax, roi in zip(axes, ROIS):
    for model_label in MODELS.keys():
        if model_label in data and roi in data[model_label]:
            times = data[model_label][roi]['times']
            accs = data[model_label][roi]['accs']
            color = MODEL_COLORS.get(model_label, '#808080')
            ax.plot(times, accs, color=color, linewidth=2.5, label=model_label, marker='o', markersize=4, markevery=2,
                    alpha=0.85)
    ax.axhline(0.5, color='k', linestyle=':', alpha=0.3, linewidth=1)
    ax.set_xlabel('Time (ms)', fontsize=11)
    ax.set_ylabel('Balanced Accuracy', fontsize=11)
    ax.set_title(f'{roi}', fontsize=12, fontweight='bold')
    ax.set_ylim([shared_y_min, shared_y_max])
    ax.grid(alpha=0.3)
    #ax.legend(fontsize=10, loc='best')

fig.suptitle('Model Comparison: Test Accuracy Curves', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(path.join(output_dir, 'curves_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()

# --- PLOT 2: Peak Bar Chart (Direct comparison of maximum performance) ---
print("Generating Plot 2: Peak Accuracy Bars...")
fig, ax = plt.subplots(figsize=(10, 6))
peak_acc_table = results_df.pivot(index='Model', columns='ROI', values='Peak Test BA')
peak_acc_table = peak_acc_table.reindex(MODELS.keys())

x = np.arange(len(peak_acc_table.index))
width = 0.8 / n_rois

for roi_idx, roi in enumerate(ROIS):
    offset = (roi_idx - (n_rois - 1) / 2) * width
    values = peak_acc_table[roi].values
    ax.bar(x + offset, values, width, label=roi, alpha=0.8)

ax.set_xlabel('Model', fontsize=11)
ax.set_ylabel('Peak Test Balanced Accuracy', fontsize=11)
ax.set_title('Peak Test Accuracy by Model and ROI', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(peak_acc_table.index, rotation=45, ha='right')
ax.axhline(0.5, color='k', linestyle=':', alpha=0.3)

# Dynamic Y-axis
all_peak_vals = peak_acc_table.values[~np.isnan(peak_acc_table.values)]
if len(all_peak_vals) > 0:
    y_min = max(0, all_peak_vals.min() - 0.05)
    y_max = min(1.0, all_peak_vals.max() + 0.05)
    ax.set_ylim([y_min, y_max])

ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(path.join(output_dir, 'peak_accuracy_bars.png'), dpi=300, bbox_inches='tight')
plt.close()

# --- PLOT 3: Heatmap (Visual density of peak performance) ---
print("Generating Plot 3: Heatmap...")
fig, ax = plt.subplots(figsize=(8, 6))
peak_acc_table = results_df.pivot(index='Model', columns='ROI', values='Peak Test BA')
v_min = 0.4
v_max = 1.0  # Using fixed visual limits based on typical performance range

im = ax.imshow(peak_acc_table.values, cmap='RdYlGn', aspect='auto', vmin=v_min, vmax=v_max)
ax.set_xticks(np.arange(len(ROIS)))
ax.set_yticks(np.arange(len(peak_acc_table.index)))
ax.set_xticklabels(ROIS)
ax.set_yticklabels(peak_acc_table.index)
for i in range(len(peak_acc_table.index)):
    for j in range(len(ROIS)):
        val = peak_acc_table.iloc[i, j]
        if not np.isnan(val):
            ax.text(j, i, f'{val:.3f}', ha='center', va='center', color='black', fontsize=10, fontweight='bold')
ax.set_title('Peak Test Accuracy Heatmap', fontsize=12, fontweight='bold')
cbar = plt.colorbar(im, ax=ax, label='Peak Test Accuracy')
plt.tight_layout()
plt.savefig(path.join(output_dir, 'peak_accuracy_heatmap.png'), dpi=300, bbox_inches='tight')
plt.close()

# --- PLOT 4: Validation vs Test Comparison (Model robustness) ---
print("Generating Plot 4: Validation vs Test Comparison...")
fig, ax = plt.subplots(figsize=(10, 6))
val_acc_table = results_df.pivot(index='Model', columns='ROI', values='Peak Validation Acc')
val_acc_table = val_acc_table.reindex(MODELS.keys())
x = np.arange(len(peak_acc_table.index))
width = 0.8 / n_rois

for roi_idx, roi in enumerate(ROIS):
    center = (roi_idx - (n_rois - 1) / 2) * width
    test_values = peak_acc_table[roi].values
    val_values = val_acc_table[roi].values

    ax.bar(x + center - width / 4, test_values, width / 2, label=f'{roi} (Test)', alpha=0.8)
    ax.bar(x + center + width / 4, val_values, width / 2, label=f'{roi} (Val)', alpha=0.5)

ax.set_xlabel('Model', fontsize=11)
ax.set_ylabel('Accuracy', fontsize=11)
ax.set_title('Validation vs Test Accuracy by Model and ROI', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(peak_acc_table.index, rotation=45, ha='right')
ax.axhline(0.5, color='k', linestyle=':', alpha=0.3)
#ax.legend(fontsize=9, ncol=2)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(path.join(output_dir, 'validation_vs_test_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()

print("\n" + "=" * 80)
print("COMPLETED. All comparison metrics and visualizations are saved in:")
print(f"{output_dir}/")
print("=" * 80)