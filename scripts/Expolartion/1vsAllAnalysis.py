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
print("Per-ROI Semantic Group Analysis")
print("=" * 80)

# ============================================================================
# SETUP
# ============================================================================

ROOT = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding"
monkey = 'monkeyF'
output_dir = "/share/klab/danthes/rdaubert/GRU/results/1vsAllAnalysis"

os.makedirs(output_dir, exist_ok=True)

# Per-ROI model directories
roi_dirs = {
    'V1': 'monkeyF_rnn_lfp_bigT_V1',
    'V4': 'monkeyF_rnn_lfp_bigT_V4',
    'IT': 'monkeyF_rnn_lfp_bigT_IT',
}

print(f"Monkey: {monkey}")
print(f"ROIs: V1, V4, IT")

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
    semantic_groups = {
        'animals': ['dog', 'monkey', 'rabbit', 'man', 'cat', 'bear', 'bird'],
        'fruits': ['banana', 'cantaloupe', 'kiwi', 'apple'],
        'objects': ['umbrella', 'ferris_wheel'],
        'plants': ['bush', 'tree', 'flower'],
    }

print(f"✓ {len(semantic_groups)} semantic groups")


# ============================================================================
# HELPER
# ============================================================================

def per_class_metrics(cms, eps=1e-12):
    """
    Expects cms with shape (n_folds, n_classes, n_classes) — axis 0 is
    averaged over at the end. Returns shape (n_classes,).
    """
    cms = np.array(cms)
    total = cms.sum(axis=(1, 2))
    tp = np.diagonal(cms, axis1=1, axis2=2)
    fn = cms.sum(axis=2) - tp
    fp = cms.sum(axis=1) - tp
    tn = total[:, None] - tp - fn - fp

    fold_recall = tp / (tp + fn + eps)
    fold_specificity = tn / (tn + fp + eps)

    return (fold_recall + fold_specificity).mean(axis=0) / 2


# ============================================================================
# LOAD PER-ROI MODELS
# ============================================================================

roi_data = {}

for roi_name, roi_dir in roi_dirs.items():
    roi_path = path.join(ROOT, roi_dir)

    filepath = path.join(roi_path, "time_resolved_confusion_matrices.pkl")

    print("Loading:", filepath)
    print(f"\nLoading {roi_name}...")
    print(f"  File: {os.path.basename(filepath)}")

    with open(filepath, "rb") as f:
        results = pkl.load(f)

    confusions = np.asarray(results["confusion_matrices"])
    confusion_labels = np.asarray(results["confusion matrix labels"])
    decoding_times = np.asarray(results["times"])

    print(f"  Raw confusion_matrices shape: {confusions.shape}")
    print(f"  n_times expected: {len(decoding_times)}")

    # compute_confusion_matrices.py saves this as (folds, time, classes, classes)
    # (it appends one (time, classes, classes) block per fold). per_class_metrics
    # needs axis 0 to be the folds axis so it can average over folds and leave
    # time intact, so we transpose to (time, folds, classes, classes) here.
    if confusions.shape[0] == len(decoding_times) and confusions.shape[1] != len(decoding_times):
        # already (time, folds, classes, classes) — e.g. from an older pkl format
        pass
    elif confusions.shape[1] == len(decoding_times):
        confusions = np.transpose(confusions, (1, 0, 2, 3))
    else:
        raise ValueError(
            f"[{roi_name}] Can't identify time axis in confusion_matrices with "
            f"shape {confusions.shape} given {len(decoding_times)} timepoints. "
            "Check compute_confusion_matrices.py output."
        )

    print(f"  Confusion matrices after orienting to (time, folds, classes, classes): {confusions.shape}")

    balanced_accs = []
    for conf_mat_at_t in confusions:  # conf_mat_at_t: (folds, classes, classes)
        bal_accs = per_class_metrics(conf_mat_at_t)
        balanced_accs.append(bal_accs)

    balanced_accs = np.array(balanced_accs)  # (time, classes)

    assert balanced_accs.shape[0] == len(decoding_times), (
        f"[{roi_name}] balanced_accs time axis ({balanced_accs.shape[0]}) doesn't match "
        f"decoding_times ({len(decoding_times)})"
    )

    roi_data[roi_name] = {
        'times': decoding_times,
        'labels': confusion_labels,
        'accs': balanced_accs,
    }

    print(f"  ✓ Shape: {balanced_accs.shape}")
    print(f"  ✓ Categories: {len(confusion_labels)}")

# ============================================================================
# RESULTS TABLE
# ============================================================================

results_table = []

for roi_name in ['V1', 'V4', 'IT']:
    if roi_name not in roi_data:
        continue

    data = roi_data[roi_name]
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
            peak_acc = np.max(group_mean)
            peak_time = times[np.argmax(group_mean)]
            early_acc = np.mean(group_mean[times < 100])

            results_table.append({
                'ROI': roi_name,
                'Group': group,
                'Peak Accuracy': peak_acc,
                'Peak Time (ms)': peak_time,
                'Early Accuracy (<100ms)': early_acc,
            })

df_results = pd.DataFrame(results_table)

csv_path = path.join(output_dir, f'{monkey}_semantic_results.csv')
df_results.to_csv(csv_path, index=False)

print("\n" + "=" * 80)
print("SEMANTIC GROUP RESULTS")
print("=" * 80)
print(df_results.to_string(index=False))

print("\nPeak Accuracy by Group and ROI:")
pivot = df_results.pivot(index='Group', columns='ROI', values='Peak Accuracy')
print(pivot.round(3))

# ============================================================================
# PLOT
# ============================================================================

print("\nGenerating plot...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

colors = {
    'animals': '#e74c3c', 'mammals': '#c0392b', 'humans': '#e67e22',
    'non_mammal_animals': '#f39c12', 'fruits': '#3498db', 'vegetables': '#2980b9',
    'other_food': '#1abc9c', 'plants': '#27ae60', 'natural_other': '#16a085',
    'vehicles': '#9b59b6', 'furniture': '#8e44ad', 'tools': '#34495e',
    'artificial_other': '#95a5a6',
}

for idx, roi_name in enumerate(['V1', 'V4', 'IT']):
    if roi_name not in roi_data:
        continue

    ax = axes[idx]
    data = roi_data[roi_name]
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
    ax.set_title(f'{roi_name}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Balanced Accuracy')
    ax.set_ylim([0.3, 0.7])
    ax.grid(alpha=0.3)
    ax.set_xlim([-50, 300])

    if idx == 0:
        ax.legend(fontsize=9, loc='lower right', ncol=2)

fig.suptitle(f'{monkey}: Semantic Group Separability Across ROIs', fontsize=16, fontweight='bold')
plt.tight_layout()

fig_path = path.join(output_dir, f'{monkey}_semantic_groups.png')
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved: {fig_path}")
plt.close()

# ============================================================================
# EMERGENCE
# ============================================================================

print("\nEmergence of semantic groups (>55% accuracy):")

for group in sorted(semantic_groups.keys()):
    print(f"\n{group.upper()}:")
    for roi_name in ['V1', 'V4', 'IT']:
        if roi_name not in roi_data:
            continue

        data = roi_data[roi_name]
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
            above_55 = np.where(group_mean > 0.55)[0]

            if len(above_55) > 0:
                first_time = times[above_55[0]]
                print(f"  {roi_name}: {first_time:.0f}ms (acc={group_mean[above_55[0]]:.3f})")
            else:
                print(f"  {roi_name}: never (peak={np.max(group_mean):.3f})")

print("\n" + "=" * 80)
print("Complete!")
print("=" * 80)