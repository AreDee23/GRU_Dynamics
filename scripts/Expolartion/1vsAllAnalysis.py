import numpy as np
import pandas as pd
import os
from os import path
import pickle as pkl
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

print("=" * 80)
print("Semantic Group Analysis: GRU Decoders (V1, V4, IT)")
print("=" * 80)

# ============================================================================
# SETUP
# ============================================================================

ROOT = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding"
monkey = 'monkeyF'
output_dir = "/share/klab/danthes/rdaubert/GRU/results/1vsAllAnalysis"

os.makedirs(output_dir, exist_ok=True)

# GRU model directories per ROI
gru_roi_dirs = {
    'GRU_V1': 'monkeyF_rnn_lfp_bigT_V1_loss_at_all_T_confM',
    'GRU_V4': 'monkeyF_rnn_lfp_bigT_V4_loss_at_all_T_confM',
    'GRU_IT': 'monkeyF_rnn_lfp_bigT_IT_loss_at_all_T_confM',
}

print(f"Monkey: {monkey}")
print(f"GRU ROIs: V1, V4, IT")

# ============================================================================
# LOAD METADATA
# ============================================================================

metadata_path = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"

try:
    stim_metadata = pd.read_csv(metadata_path)
    print(f"✓ Metadata: {len(stim_metadata)} stimuli")
    USE_METADATA = True
except FileNotFoundError:
    print(f"⚠ Metadata not found")
    USE_METADATA = False

# ============================================================================
# SEMANTIC GROUPS
# ============================================================================

if USE_METADATA:
    semantic_groups = {
        'mammals': stim_metadata[(stim_metadata['mammal'] == 1) & (stim_metadata['human'] == 0)][
            'category'].unique().tolist(),
        'humans': stim_metadata[stim_metadata['human'] == 1]['category'].unique().tolist(),
        'human_face': stim_metadata[stim_metadata['human_face'] == 1]['category'].unique().tolist(),
        'non_mammal_animals': stim_metadata[(stim_metadata['animal'] == 1) & (stim_metadata['mammal'] == 0)][
            'category'].unique().tolist(),
        'fruits': stim_metadata[stim_metadata['fruit'] == 1]['category'].unique().tolist(),
        'vegetables': stim_metadata[stim_metadata['vegetable'] == 1]['category'].unique().tolist(),
        'other_food': stim_metadata[
            (stim_metadata['food'] == 1) & (stim_metadata['fruit'] == 0) & (stim_metadata['vegetable'] == 0)][
            'category'].unique().tolist(),
        'plants': stim_metadata[(stim_metadata['plants'] == 1) & (stim_metadata['food'] == 0)][
            'category'].unique().tolist(),
        'natural_other': stim_metadata[
            (stim_metadata['natural'] == 1) & (stim_metadata['food'] == 0) & (stim_metadata['plants'] == 0) & (
                        stim_metadata['animate'] == 0)]['category'].unique().tolist(),
        'vehicles': stim_metadata[stim_metadata['vehicles'] == 1]['category'].unique().tolist(),
        'furniture': stim_metadata[stim_metadata['furniture'] == 1]['category'].unique().tolist(),
        'tools': stim_metadata[stim_metadata['tools'] == 1]['category'].unique().tolist(),
        'artificial_other': stim_metadata[(stim_metadata['artificial'] == 1) & (stim_metadata['vehicles'] == 0) & (
                    stim_metadata['furniture'] == 0) & (stim_metadata['tools'] == 0)]['category'].unique().tolist(),
    }
    semantic_groups = {k: list(set(v)) for k, v in semantic_groups.items() if len(v) > 0}
else:
    semantic_groups = {}

# ============================================================================
# DISPLAY CONTROL -- edit these to customize what shows up in the plots
# ============================================================================

GROUPS_TO_EXCLUDE = [
    # 'other_food',
    # 'artificial_oth,r',
]


EXTRA_CATEGORIES = [
    "apple",
    'arm', "crayon", "table"

]

if USE_METADATA:
    all_known_categories = set(stim_metadata['category'].unique())
    for cat in EXTRA_CATEGORIES:
        if cat not in all_known_categories:
            print(f"WARNING: '{cat}' in EXTRA_CATEGORIES not found in stimulus_information.csv "
                  f"-- skipping.")
            continue
        # prefix with "cat:" so it's visually distinguishable from semantic
        # groups in legends/tables, and can't collide with a real group name
        semantic_groups[f"cat:{cat}"] = [cat]

for excluded in GROUPS_TO_EXCLUDE:
    if excluded in semantic_groups:
        del semantic_groups[excluded]
    else:
        print(f"WARNING: '{excluded}' in GROUPS_TO_EXCLUDE was not found among "
              f"current groups -- nothing removed for this entry.")

print(f"✓ {len(semantic_groups)} groups/categories will be shown: {sorted(semantic_groups.keys())}")

# ============================================================================
# LOAD GRU MODELS (V1, V4, IT)
# ============================================================================
#
# IMPORTANT: this loads ALREADY-COMPUTED balanced accuracies, produced by
# convert_confusion_to_accuracy.py and saved as "balanced_accuracy.pkl"
# (a SEPARATE file from the raw "time_resolved_confusion_matrices.pkl" —
# the converter no longer overwrites the raw file). The array is stored
# under the "rdms" key but is shape [n_times, n_classes] (per-class
# balanced accuracy), NOT a square confusion/RDM matrix. Do NOT try to
# re-derive accuracy from it here — the converter already did that.
# Run convert_confusion_to_accuracy.py first if "balanced_accuracy.pkl"
# doesn't exist yet for a given ROI.

print("\n" + "="*80)
print("LOADING GRU DECODERS")
print("="*80)

gru_data = {}

for model_name, roi_dir in gru_roi_dirs.items():
    roi_path = path.join(ROOT, roi_dir)
    filepath = path.join(roi_path, "balanced_accuracy.pkl")

    if not path.exists(filepath):
        print(f"⚠ Skipping {model_name}: {filepath} not found "
              f"(run convert_confusion_to_accuracy.py first)")
        continue

    print(f"\nLoading {model_name}...")
    print(f"  File: {filepath}")

    with open(filepath, "rb") as f:
        results = pkl.load(f)

    # Already balanced accuracies (see note above), shape [n_times, n_classes]
    balanced_accs    = np.asarray(results["rdms"])
    confusion_labels = np.asarray(results["categories"])
    decoding_times   = np.asarray(results["times"])
    n_folds          = results["n_folds"]

    if balanced_accs.ndim != 2:
        raise ValueError(
            f"[{model_name}] expected balanced_accs to be 2D [time, classes], "
            f"got shape {balanced_accs.shape}. This file may still contain raw "
            f"confusion matrices -- run the converter script on it first."
        )

    print(f"  Balanced accuracy shape (averaged across {n_folds} folds): {balanced_accs.shape}")

    gru_data[model_name] = {
        'times': decoding_times,
        'labels': confusion_labels,
        'accs': balanced_accs,
    }

    print(f"  ✓ Shape: {balanced_accs.shape}")
    print(f"  ✓ Categories: {len(confusion_labels)}")

if not gru_data:
    print("\n✗ No data loaded!")
    exit(1)


# ============================================================================
# RESULTS TABLE
# ============================================================================

print("\n" + "="*80)
print("COMPUTING SEMANTIC GROUP METRICS")
print("="*80)

results_table = []

for model_name in sorted(gru_data.keys()):
    data = gru_data[model_name]
    times = data['times']
    accs = data['accs']
    labels = data['labels']

    print(f"\n{model_name}:")

    for group, cats in semantic_groups.items():
        group_accs = []
        for cat in cats:
            matches = np.where(labels == cat)[0]
            if len(matches) > 0:
                group_accs.append(accs[:, matches[0]])

        if group_accs:
            group_mean = np.mean(group_accs, axis=0)
            peak_acc = np.max(group_mean)
            peak_time = times[np.argmax(group_mean)]
            early_acc = np.mean(group_mean[times < 100])

            results_table.append({
                'Model': model_name,
                'Group': group,
                'Peak Accuracy': peak_acc,
                'Peak Time (ms)': peak_time,
                'Early Accuracy (<100ms)': early_acc,
            })

            print(f"  {group}: peak={peak_acc:.3f} at {peak_time:.0f}ms")

df_results = pd.DataFrame(results_table)

csv_path = path.join(output_dir, f'{monkey}_GRU_semantic_results_confM.csv')
df_results.to_csv(csv_path, index=False)

print("\n" + "=" * 80)
print("SEMANTIC GROUP RESULTS")
print("=" * 80)
print(df_results.to_string(index=False))

print("\nPeak Accuracy by Group and ROI:")
pivot = df_results.pivot(index='Group', columns='Model', values='Peak Accuracy')
print(pivot.round(3))

# ============================================================================
# PLOT
# ============================================================================

print("\nGenerating plots...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

colors = {
    'mammals': '#c0392b', 'humans': '#e67e22',
    'non_mammal_animals': '#f39c12', 'fruits': '#3498db', 'vegetables': '#2980b9',
    'other_food': '#1abc9c', 'plants': '#27ae60', 'natural_other': '#16a085',
    'vehicles': '#9b59b6', 'furniture': '#8e44ad', 'tools': '#34495e',
    'artificial_other': '#95a5a6',
}

# assign distinct colors to individual categories (cat: prefix) so they
# don't all fall back to the same gray -- cycles through a bright,
# visually distinct palette separate from the semantic-group colors above
_single_cat_palette = plt.cm.Set1(np.linspace(0, 1, 9))
_single_cat_names = [g for g in semantic_groups if g.startswith("cat:")]
for i, cat_group in enumerate(_single_cat_names):
    colors[cat_group] = _single_cat_palette[i % len(_single_cat_palette)]

# ---------------------------------------------------------------- data-driven y-axis
# Compute the actual min/max across ALL groups/ROIs (mean +/- std band, not
# just the mean line) so the axis fits the real data instead of clipping
# peaks (e.g. a fixed 0.3-0.7 range silently cuts off anything above 70%
# balanced accuracy, which is easy to miss since matplotlib doesn't warn).
all_band_values = []
for model_name in gru_data:
    data = gru_data[model_name]
    accs = data['accs']
    labels = data['labels']
    for group, cats in semantic_groups.items():
        group_accs = []
        for cat in cats:
            matches = np.where(labels == cat)[0]
            if len(matches) > 0:
                group_accs.append(accs[:, matches[0]])
        if group_accs:
            group_mean = np.mean(group_accs, axis=0)
            group_std = np.std(group_accs, axis=0)
            all_band_values.append(group_mean - group_std)
            all_band_values.append(group_mean + group_std)

all_band_values = np.concatenate(all_band_values)
data_min, data_max = all_band_values.min(), all_band_values.max()
padding = 0.05 * (data_max - data_min)
# always include the 0.5 chance line with a little headroom around it,
# even if the data happens to hug exactly 0.5 everywhere
y_lo = min(data_min - padding, 0.48)
y_hi = max(data_max + padding, 0.52)
print(f"  y-axis range set to [{y_lo:.3f}, {y_hi:.3f}] "
      f"(data range [{data_min:.3f}, {data_max:.3f}] + padding)")

roi_plot_order = [m for m in ['GRU_V1', 'GRU_V4', 'GRU_IT'] if m in gru_data]

for idx, model_name in enumerate(roi_plot_order):
    ax = axes[idx]
    data = gru_data[model_name]
    times = data['times']
    accs = data['accs']
    labels = data['labels']

    for group, cats in semantic_groups.items():
        group_accs = []
        for cat in cats:
            matches = np.where(labels == cat)[0]
            if len(matches) > 0:
                group_accs.append(accs[:, matches[0]])

        if group_accs:
            group_mean = np.mean(group_accs, axis=0)
            group_std = np.std(group_accs, axis=0)

            color = colors.get(group, '#cccccc')
            ax.plot(times, group_mean, label=group, color=color, linewidth=2.5, alpha=0.8)
            ax.fill_between(times, group_mean - group_std, group_mean + group_std,
                            alpha=0.1, color=color)

    ax.axhline(0.5, color='k', linestyle='--', alpha=0.3, linewidth=1.5)
    ax.set_title(model_name, fontsize=14, fontweight='bold')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Balanced Accuracy')
    ax.set_ylim([y_lo, y_hi])
    ax.grid(alpha=0.3)
    ax.set_xlim([times.min(), times.max()])

    if idx == 0:
        ax.legend(fontsize=9, loc='upper left', ncol=2)

fig.suptitle(f'{monkey}: GRU Decoders — Semantic Group Separability Across ROIs', fontsize=16, fontweight='bold')
plt.tight_layout()

fig_path = path.join(output_dir, f'{monkey}_GRU_semantic_groups_confM.png')
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {fig_path}")
plt.close()

# ============================================================================
# EMERGENCE ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("EMERGENCE OF SEMANTIC GROUPS (>55% accuracy)")
print("="*80)

EMERGENCE_THRESHOLD = 0.70
emergence_rows = []

for group in sorted(semantic_groups.keys()):
    print(f"\n{group.upper()}:")
    for model_name in sorted(gru_data.keys()):
        data = gru_data[model_name]
        times = data['times']
        accs = data['accs']
        labels = data['labels']

        group_accs = []
        for cat in semantic_groups[group]:
            matches = np.where(labels == cat)[0]
            if len(matches) > 0:
                group_accs.append(accs[:, matches[0]])

        if group_accs:
            group_mean = np.mean(group_accs, axis=0)
            above_thresh = np.where(group_mean > EMERGENCE_THRESHOLD)[0]

            if len(above_thresh) > 0:
                first_time = times[above_thresh[0]]
                acc_at_onset = group_mean[above_thresh[0]]
                print(f"  {model_name}: {first_time:.0f}ms (acc={acc_at_onset:.3f})")
            else:
                first_time = np.nan
                acc_at_onset = np.nan
                print(f"  {model_name}: never (peak={np.max(group_mean):.3f})")

            emergence_rows.append({
                'Group': group,
                'Model': model_name,
                'Onset_ms': first_time,
                'Acc_at_onset': acc_at_onset,
            })

emergence_df = pd.DataFrame(emergence_rows)
emergence_csv_path = path.join(output_dir, f'{monkey}_GRU_semantic_emergence.csv')
emergence_df.to_csv(emergence_csv_path, index=False)
print(f"\n✓ Saved emergence table: {emergence_csv_path}")

# ---------------------------------------------------------------- emergence plot
print("\nGenerating emergence plot...")

roi_colors = {'GRU_V1': '#3498db', 'GRU_V4': '#e67e22', 'GRU_IT': '#c0392b'}
roi_order = ['GRU_V1', 'GRU_V4', 'GRU_IT']   # early -> late visual hierarchy, plotting order

# sort groups by IT onset time (fastest-emerging group at top), fall back to
# mean onset across ROIs for groups where IT never crossed threshold
def sort_key(group):
    it_row = emergence_df[(emergence_df['Group'] == group) & (emergence_df['Model'] == 'GRU_IT')]
    if len(it_row) and not np.isnan(it_row['Onset_ms'].values[0]):
        return it_row['Onset_ms'].values[0]
    group_rows = emergence_df[emergence_df['Group'] == group]
    vals = group_rows['Onset_ms'].dropna().values
    return vals.mean() if len(vals) else np.inf

groups_sorted = sorted(semantic_groups.keys(), key=sort_key)

fig, ax = plt.subplots(figsize=(9, max(5, 0.4 * len(groups_sorted))))

y_positions = np.arange(len(groups_sorted))

for roi_idx, model_name in enumerate(roi_order):
    if model_name not in gru_data:
        continue
    onset_vals = []
    y_vals = []
    for y_pos, group in zip(y_positions, groups_sorted):
        row = emergence_df[(emergence_df['Group'] == group) & (emergence_df['Model'] == model_name)]
        if len(row) and not np.isnan(row['Onset_ms'].values[0]):
            onset_vals.append(row['Onset_ms'].values[0])
            y_vals.append(y_pos)

    # small vertical offset per ROI so the three dots per group don't overlap
    offset = (roi_idx - 1) * 0.18
    y_vals_offset = np.array(y_vals) + offset

    ax.scatter(onset_vals, y_vals_offset, color=roi_colors.get(model_name, 'gray'),
               s=60, label=model_name, zorder=3, edgecolor='white', linewidth=0.5)

    # stem lines from a common baseline for readability
    for ov, yv in zip(onset_vals, y_vals_offset):
        ax.plot([times.min(), ov], [yv, yv], color=roi_colors.get(model_name, 'gray'),
                 alpha=0.25, linewidth=1.5, zorder=1)

ax.set_yticks(y_positions)
ax.set_yticklabels(groups_sorted)
ax.invert_yaxis()   # fastest-emerging group at top
ax.set_xlabel(f'Onset time (ms) — first crossing {EMERGENCE_THRESHOLD*100:.0f}% balanced accuracy')
ax.set_title(f'{monkey}: Semantic group emergence onset\n(sorted by IT onset time; dots omitted where threshold was never crossed)',
             fontsize=12, fontweight='bold')
ax.axvline(0, color='k', lw=0.8, ls='--', alpha=0.5)
ax.grid(axis='x', alpha=0.3)
ax.legend(loc='lower right', fontsize=9)
plt.tight_layout()

emergence_fig_path = path.join(output_dir, f'{monkey}_GRU_semantic_emergence.png')
plt.savefig(emergence_fig_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {emergence_fig_path}")
plt.close()

print("\n" + "=" * 80)
print("Complete!")
print(f"Results saved to: {output_dir}/")
print("=" * 80)

# ============================================================================
# EMERGENCE ANALYSIS v2 -- BASELINE-RELATIVE THRESHOLD
# ============================================================================
#
# The fixed 0.55 threshold above is a hand-picked, arbitrary cutoff -- it
# has no connection to the actual noise level of each specific group/ROI
# curve, and doesn't guard against picking up a single noisy blip as
# "onset". This section adds a MORE PRINCIPLED (but still not fully
# publication-grade -- see note below) alternative alongside it, without
# removing the original analysis:
#
#   1. For each group/ROI curve, use the PRESTIMULUS period (times < 0,
#      which you already have from the -50 to 0ms portion of the window)
#      as an empirical estimate of the noise floor: mean + std under
#      "no real signal" conditions, specific to that curve.
#   2. Threshold = prestim_mean + N_SD * prestim_std (N_SD configurable).
#   3. Require the curve to stay above threshold for
#      MIN_CONSECUTIVE_TIMEPOINTS in a row, not just one sample, as a
#      cheap guard against single-timepoint noise spikes being mistaken
#      for real onset (a lightweight stand-in for proper cluster
#      correction).
#
# NOTE: this is still not equivalent to real cluster-based permutation
# testing (which would build a null via label-shuffling/fold-resampling
# and formally correct for multiple comparisons across time). It's a
# quick, defensible improvement over a flat 0.55 cutoff, using data you
# already have -- treat onset times from this section as "more robust
# than v1" rather than as formal statistical significance.

print("\n" + "=" * 80)
print("EMERGENCE ANALYSIS v2: baseline-relative threshold (prestimulus mean + N*SD)")
print("=" * 80)

N_SD = 2.0
MIN_CONSECUTIVE_TIMEPOINTS = 2   # require this many timepoints in a row above threshold

emergence_v2_rows = []

for group in sorted(semantic_groups.keys()):
    print(f"\n{group.upper()}:")
    for model_name in sorted(gru_data.keys()):
        data = gru_data[model_name]
        times = data['times']
        accs = data['accs']
        labels = data['labels']

        group_accs = []
        for cat in semantic_groups[group]:
            matches = np.where(labels == cat)[0]
            if len(matches) > 0:
                group_accs.append(accs[:, matches[0]])

        if not group_accs:
            continue

        group_mean = np.mean(group_accs, axis=0)

        prestim_mask = times < 0
        if prestim_mask.sum() < 2:
            print(f"  {model_name}: SKIPPED -- fewer than 2 prestimulus timepoints "
                  f"available (times range {times.min():.0f} to {times.max():.0f}ms), "
                  f"can't estimate a baseline noise floor for this run's decode window.")
            emergence_v2_rows.append({
                'Group': group, 'Model': model_name,
                'Onset_ms': np.nan, 'Threshold': np.nan,
                'Baseline_mean': np.nan, 'Baseline_std': np.nan,
            })
            continue

        baseline_mean = group_mean[prestim_mask].mean()
        baseline_std = group_mean[prestim_mask].std()
        threshold = baseline_mean + N_SD * baseline_std

        above = group_mean > threshold

        # find first run of MIN_CONSECUTIVE_TIMEPOINTS consecutive True values
        onset_time = np.nan
        onset_acc = np.nan
        for i in range(len(above) - MIN_CONSECUTIVE_TIMEPOINTS + 1):
            if above[i:i + MIN_CONSECUTIVE_TIMEPOINTS].all():
                onset_time = times[i]
                onset_acc = group_mean[i]
                break

        if not np.isnan(onset_time):
            print(f"  {model_name}: {onset_time:.0f}ms (acc={onset_acc:.3f}, "
                  f"threshold={threshold:.3f}, baseline={baseline_mean:.3f}±{baseline_std:.3f})")
        else:
            print(f"  {model_name}: never sustained above threshold={threshold:.3f} "
                  f"(baseline={baseline_mean:.3f}±{baseline_std:.3f}, peak={group_mean.max():.3f})")

        emergence_v2_rows.append({
            'Group': group, 'Model': model_name,
            'Onset_ms': onset_time, 'Threshold': threshold,
            'Baseline_mean': baseline_mean, 'Baseline_std': baseline_std,
        })

emergence_v2_df = pd.DataFrame(emergence_v2_rows)
emergence_v2_csv_path = path.join(output_dir, f'{monkey}_GRU_semantic_emergence_baseline_relative_confM.csv')
emergence_v2_df.to_csv(emergence_v2_csv_path, index=False)
print(f"\n✓ Saved: {emergence_v2_csv_path}")

# ---------------------------------------------------------------- plot (same style as v1, separate file)
print("\nGenerating baseline-relative emergence plot...")

def sort_key_v2(group):
    it_row = emergence_v2_df[(emergence_v2_df['Group'] == group) & (emergence_v2_df['Model'] == 'GRU_IT')]
    if len(it_row) and not np.isnan(it_row['Onset_ms'].values[0]):
        return it_row['Onset_ms'].values[0]
    group_rows = emergence_v2_df[emergence_v2_df['Group'] == group]
    vals = group_rows['Onset_ms'].dropna().values
    return vals.mean() if len(vals) else np.inf

groups_sorted_v2 = sorted(semantic_groups.keys(), key=sort_key_v2)
y_positions_v2 = np.arange(len(groups_sorted_v2))

fig, ax = plt.subplots(figsize=(9, max(5, 0.4 * len(groups_sorted_v2))))

for roi_idx, model_name in enumerate(roi_order):
    if model_name not in gru_data:
        continue
    onset_vals = []
    y_vals = []
    for y_pos, group in zip(y_positions_v2, groups_sorted_v2):
        row = emergence_v2_df[(emergence_v2_df['Group'] == group) & (emergence_v2_df['Model'] == model_name)]
        if len(row) and not np.isnan(row['Onset_ms'].values[0]):
            onset_vals.append(row['Onset_ms'].values[0])
            y_vals.append(y_pos)

    offset = (roi_idx - 1) * 0.18
    y_vals_offset = np.array(y_vals) + offset

    ax.scatter(onset_vals, y_vals_offset, color=roi_colors.get(model_name, 'gray'),
               s=60, label=model_name, zorder=3, edgecolor='white', linewidth=0.5)
    for ov, yv in zip(onset_vals, y_vals_offset):
        ax.plot([times.min(), ov], [yv, yv], color=roi_colors.get(model_name, 'gray'),
                 alpha=0.25, linewidth=1.5, zorder=1)

ax.set_yticks(y_positions_v2)
ax.set_yticklabels(groups_sorted_v2)
ax.invert_yaxis()
ax.set_xlabel(f'Onset time (ms) — first {MIN_CONSECUTIVE_TIMEPOINTS}+ consecutive timepoints above '
              f'prestim baseline + {N_SD:.0f}·SD (per group/ROI)')
ax.set_title(f'{monkey}: Semantic group emergence onset (baseline-relative threshold)\n'
             f'sorted by IT onset time; more robust to noise than fixed-0.55 version',
             fontsize=12, fontweight='bold')
ax.axvline(0, color='k', lw=0.8, ls='--', alpha=0.5)
ax.grid(axis='x', alpha=0.3)
ax.legend(loc='lower right', fontsize=9)
plt.tight_layout()

emergence_v2_fig_path = path.join(output_dir, f'{monkey}_GRU_semantic_emergence_baseline_relative_confM.png')
plt.savefig(emergence_v2_fig_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {emergence_v2_fig_path}")
plt.close()

print("\n" + "=" * 80)
print("All emergence analyses complete (v1: fixed 0.55 threshold, "
      "v2: baseline-relative threshold)")
print(f"Results saved to: {output_dir}/")
print("=" * 80)