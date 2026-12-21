import sys
import numpy as np
import glob
from os import path
import pickle as pkl
import matplotlib.pyplot as plt
import os
import pandas as pd

# ============================================================================
# CONFIGURATION: Add/remove models here
# ============================================================================

# Format: 'model_label': 'model_prefix'
# Script auto-builds: {prefix}_V1, {prefix}_V4, {prefix}_IT

MODELS = {
    'loss_at_all_T (-50-350ms)': 'monkeyF_rnn_lfp_-50-350_loss_at_all_TS',
    'loss_at_last_T (-50-350ms)': 'monkeyF_rnn_lfp_-50-350_loss_at_last_TS',
    'averaged': 'monkeyF_rnn_lfp_averaged_40steps_2_-50-350_loss_at_all_TS',
}
ROIS = ['V1', 'V4', 'IT']
ROOT = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding"
output_dir = "/share/klab/danthes/rdaubert/GRU/results/model_performance"
os.makedirs(output_dir, exist_ok=True)

# Colors for each model (models without an entry get gray)
MODEL_COLORS = {
    'loss_at_all_T (50-250ms)': '#A23B72',
    'loss_at_all_T (-50-350ms)': '#F18F01',
    'loss_at_last_T (-50-350ms)': 'blue',
    'loss_at_all_T (-50-350ms)bin:1': 'red',
    'loss_at_all_T (-50-350ms)bin:5': 'green',
    'combined model': 'orange',
    'averaged': 'purple',
}


# ============================================================================
# HELPERS
# ============================================================================

def get_times(results, accs, label):
    """
    Return a time axis with the same length as accs, or raise.

    If the pickle stores a times array of the right length, use it.
    Otherwise derive the step from decode_cfg. This assumes accs[i] starts
    at t0 + i * step. It does not guess a step size.
    """
    n = len(accs)
    times = (np.asarray(results["times"], dtype=float).ravel()
             if "times" in results else np.array([]))
    if len(times) == n:
        return times

    cfg = results.get("decode_cfg") or {}
    t0 = cfg.get("decode_time_first")
    t1 = cfg.get("decode_time_last")
    if t0 is None or t1 is None:
        raise ValueError(
            f"{label}: {n} accuracies but {len(times)} stored times, and "
            f"decode_time_first/last are missing from decode_cfg")

    step = (t1 - t0) / n
    print(f"  ! {label}: {n} points, {len(times)} stored times; "
          f"derived step = {step:g} ms from decode_cfg "
          f"({t0 + step * 0:.0f}..{t0 + step * (n - 1):.0f} ms)")
    return t0 + step * np.arange(n)


# ============================================================================
# LOAD DATA
# ============================================================================

print("=" * 80)
print("Loading models...")
print("=" * 80)

data = {}  # data[model_label][roi] = {times, accs, peak_val_acc, has_time_axis, final_acc}

for model_label, model_prefix in MODELS.items():
    print(f"\n{model_label}:")
    data[model_label] = {}

    for roi in ROIS:
        full_dir_name = f"{model_prefix}_{roi}"
        roi_path = path.join(ROOT, full_dir_name)

        pkl_files = glob.glob(f"{roi_path}/*.pkl")
        if not pkl_files:
            print(f"  ✗ {roi}: no results found ({full_dir_name})")
            continue

        try:
            with open(pkl_files[0], "rb") as f:
                results = pkl.load(f)

            accs = np.asarray(results["balanced_accuracy"], dtype=float).ravel()
            times = get_times(results, accs, f"{model_label} / {roi}")

            data[model_label][roi] = {
                'times': times,
                'accs': accs,
                'peak_val_acc': results.get("peak_validation_accuracy", np.nan),
                'has_time_axis': True,
                'final_acc': accs[-1],
            }

            print(f"  ✓ {roi}: peak test BA = {accs.max():.4f} "
                  f"@ {times[accs.argmax()]:.0f} ms, "
                  f"final = {accs[-1]:.4f}, "
                  f"peak val acc = {data[model_label][roi]['peak_val_acc']:.4f}")

        except Exception as e:
            print(f"  ✗ {roi}: error — {e}")

# ============================================================================
# COMPUTE STATS
# ============================================================================

print("\n" + "=" * 80)
print("COMPUTING STATS")
print("=" * 80)

results_table = []

for model_label in MODELS.keys():
    if model_label not in data:
        continue

    print(f"\n{model_label}:")

    for roi in ROIS:
        if roi not in data[model_label]:
            print(f"  {roi}: no data")
            continue

        info = data[model_label][roi]
        accs = info['accs']
        times = info['times']
        peak_val_acc = info['peak_val_acc']

        peak_acc = accs.max()
        peak_time = times[accs.argmax()]
        mean_acc = accs.mean()
        final_acc = info['final_acc']

        results_table.append({
            'Model': model_label,
            'ROI': roi,
            'Peak Test BA': peak_acc,
            'Peak Test Time (ms)': peak_time,
            'Mean Test BA': mean_acc,
            'Final Test BA': final_acc,
            'Peak Validation Acc': peak_val_acc,
        })

        print(f"  {roi}: peak test={peak_acc:.4f} @ {peak_time:.0f}ms, "
              f"mean={mean_acc:.4f}, final={final_acc:.4f}, "
              f"peak_val={peak_val_acc:.4f}")

results_df = pd.DataFrame(results_table)

if len(results_df) == 0:
    print("\n✗ No data loaded!")
    sys.exit(1)

csv_path = path.join(output_dir, 'comparison_stats.csv')
results_df.to_csv(csv_path, index=False)
print(f"\n✓ Saved: {csv_path}")

# ============================================================================
# PLOT 1: Curves per ROI - UNIFIED Y-AXIS
# ============================================================================

print("\nGenerating plots...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# First pass: shared y-limits
all_accs_all_rois = []
for roi in ROIS:
    for model_label in MODELS.keys():
        if model_label not in data or roi not in data[model_label]:
            continue
        all_accs_all_rois.append(data[model_label][roi]['accs'])

if all_accs_all_rois:
    all_accs_flat = np.concatenate(all_accs_all_rois)
    shared_y_min = max(0, all_accs_flat.min() - 0.05)
    shared_y_max = min(1.0, all_accs_flat.max() + 0.05)
else:
    shared_y_min, shared_y_max = 0, 1

# Second pass: plot. Legend is drawn on every panel so that models with
# data in only some ROIs (e.g. 'averaged') are labelled wherever they appear.
for roi_idx, roi in enumerate(ROIS):
    ax = axes[roi_idx]

    for model_label in MODELS.keys():
        if model_label not in data or roi not in data[model_label]:
            continue
        info = data[model_label][roi]

        ax.plot(info['times'], info['accs'],
                color=MODEL_COLORS.get(model_label, '#808080'),
                linewidth=2.5, label=model_label,
                marker='o', markersize=4, markevery=1, alpha=0.85)

    ax.axhline(0.01, color='k', linestyle=':', alpha=0.3, linewidth=1,
               label='chance (0.01)')
    ax.set_xlabel('Time (ms)', fontsize=11)
    ax.set_ylabel('Balanced Accuracy', fontsize=11)
    ax.set_title(f'{roi}', fontsize=12, fontweight='bold')
    ax.set_ylim([shared_y_min, shared_y_max])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='best')

fig.suptitle('Model Comparison: Test Accuracy Curves',
             fontsize=14, fontweight='bold')
plt.tight_layout()
fig_path = path.join(output_dir, 'curves_comparison.png')
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {fig_path}")
plt.close()

# ============================================================================
# PLOT 2: Peak accuracy by model and ROI
# ============================================================================

fig, ax = plt.subplots(figsize=(10, 6))

peak_acc_table = results_df.pivot(index='Model', columns='ROI', values='Peak Test BA')
peak_acc_table = peak_acc_table.reindex(MODELS.keys())

x = np.arange(len(peak_acc_table.index))
width = 0.25

for roi_idx, roi in enumerate(ROIS):
    offset = (roi_idx - 1) * width
    values = peak_acc_table[roi].values
    ax.bar(x + offset, values, width, label=roi, alpha=0.8)

ax.set_xlabel('Model', fontsize=11)
ax.set_ylabel('Peak Test Balanced Accuracy', fontsize=11)
ax.set_title('Peak Test Accuracy by Model and ROI', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(peak_acc_table.index, rotation=45, ha='right')

all_peak_vals = peak_acc_table.values[~np.isnan(peak_acc_table.values)]
if len(all_peak_vals) > 0:
    ax.set_ylim([max(0, all_peak_vals.min() - 0.05), min(1.0, all_peak_vals.max() + 0.05)])

ax.axhline(0.01, color='k', linestyle=':', alpha=0.3, label='chance (0.01)')
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
fig_path = path.join(output_dir, 'peak_accuracy_bars.png')
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {fig_path}")
plt.close()

# ============================================================================
# PLOT 3: Heatmap of peak test accuracies
# ============================================================================

fig, ax = plt.subplots(figsize=(8, 6))

all_peak_vals = peak_acc_table.values[~np.isnan(peak_acc_table.values)]
v_min = max(0, all_peak_vals.min() - 0.05)
v_max = min(1.0, all_peak_vals.max() + 0.05)

im = ax.imshow(peak_acc_table.values, cmap='RdYlGn', aspect='auto', vmin=v_min, vmax=v_max)

ax.set_xticks(np.arange(len(ROIS)))
ax.set_yticks(np.arange(len(peak_acc_table.index)))
ax.set_xticklabels(ROIS)
ax.set_yticklabels(peak_acc_table.index)

for i in range(len(peak_acc_table.index)):
    for j in range(len(ROIS)):
        val = peak_acc_table.iloc[i, j]
        if not np.isnan(val):
            ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                    color='black', fontsize=10, fontweight='bold')

ax.set_title('Peak Test Accuracy Heatmap', fontsize=12, fontweight='bold')
cbar = plt.colorbar(im, ax=ax)
cbar.set_label(f'Peak Test Accuracy (range: {v_min:.3f}-{v_max:.3f})', fontsize=10)

# No plt.tight_layout() here: it conflicts with colorbars; bbox_inches handles spacing
fig_path = path.join(output_dir, 'peak_accuracy_heatmap.png')
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {fig_path}")
plt.close()

# ============================================================================
# PLOT 4: Validation vs Test Accuracy Comparison
# ============================================================================

fig, ax = plt.subplots(figsize=(10, 6))

val_acc_table = results_df.pivot(index='Model', columns='ROI', values='Peak Validation Acc')
val_acc_table = val_acc_table.reindex(MODELS.keys())

x = np.arange(len(peak_acc_table.index))
width = 0.25

for roi_idx, roi in enumerate(ROIS):
    offset = (roi_idx - 1) * width
    test_values = peak_acc_table[roi].values
    val_values = val_acc_table[roi].values

    ax.bar(x + offset - 0.125, test_values, width / 2, label=f'{roi} (Test)', alpha=0.8)
    ax.bar(x + offset + 0.125, val_values, width / 2, label=f'{roi} (Val)', alpha=0.5)

ax.set_xlabel('Model', fontsize=11)
ax.set_ylabel('Accuracy', fontsize=11)
ax.set_title('Validation vs Test Accuracy by Model and ROI', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(peak_acc_table.index, rotation=45, ha='right')

all_vals = np.concatenate([peak_acc_table.values.flatten(), val_acc_table.values.flatten()])
all_vals = all_vals[~np.isnan(all_vals)]
if len(all_vals) > 0:
    ax.set_ylim([max(0, all_vals.min() - 0.05), min(1.0, all_vals.max() + 0.05)])

ax.axhline(0.01, color='k', linestyle=':', alpha=0.3, label='chance (0.01)')
ax.legend(fontsize=9, ncol=2)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
fig_path = path.join(output_dir, 'validation_vs_test_comparison.png')
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {fig_path}")
plt.close()

# ============================================================================
# SUMMARY TABLE
# ============================================================================

print("\n" + "=" * 80)
print("SUMMARY TABLE")
print("=" * 80)
print(results_df.to_string(index=False))

# ============================================================================
# VALIDATION VS TEST ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("VALIDATION vs TEST ACCURACY")
print("=" * 80)

for model_label in MODELS.keys():
    print(f"\n{model_label}:")
    model_data = results_df[results_df['Model'] == model_label]

    for roi in ROIS:
        roi_data = model_data[model_data['ROI'] == roi]
        if len(roi_data) > 0:
            val_acc = roi_data['Peak Validation Acc'].values[0]
            test_acc = roi_data['Peak Test BA'].values[0]
            diff = test_acc - val_acc
            print(f"  {roi}: Val={val_acc:.4f}, Test={test_acc:.4f}, Diff={diff:+.4f}")

# ============================================================================
# PAIRWISE DIFFERENCES
# ============================================================================

print("\n" + "=" * 80)
print("PAIRWISE DIFFERENCES (Peak Test Accuracy)")
print("=" * 80)

model_list = list(MODELS.keys())
if len(model_list) > 1:
    for i, model1 in enumerate(model_list):
        for model2 in model_list[i + 1:]:
            print(f"\n{model1} vs {model2}:")
            for roi in ROIS:
                data1 = results_df[(results_df['Model'] == model1) & (results_df['ROI'] == roi)]
                data2 = results_df[(results_df['Model'] == model2) & (results_df['ROI'] == roi)]
                if len(data1) > 0 and len(data2) > 0:
                    diff = data1['Peak Test BA'].values[0] - data2['Peak Test BA'].values[0]
                    print(f"  {roi}: {model1} - {model2} = {diff:+.4f}")

print("\n" + "=" * 80)
print("✓ Done!")
print(f"Results saved to: {output_dir}/")
print("=" * 80)