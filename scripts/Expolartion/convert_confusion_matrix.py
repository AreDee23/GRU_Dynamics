"""
convert_confusion_to_accuracy.py (FIXED)
-------------------------------------------
Converts raw time-resolved confusion matrices into per-class balanced
accuracy, per timepoint, averaged across folds.

FIX vs earlier version: the earlier version computed
    per_class_acc = diag(cm) / row_sum(cm)
which is just RECALL (sensitivity), not true balanced accuracy. For a
100-class one-vs-rest setting, recall alone can look deceptively low/flat
even when the model has learned something, because it ignores how well
each class is being correctly REJECTED (specificity) by the model, which
in a 100-class setting is usually very high and can partially compensate.
This version computes real balanced accuracy = (recall + specificity)/2,
matching the definition used in the original 1vsAllAnalysis.py's
per_class_metrics() helper.

Also writes to a SEPARATE file ("balanced_accuracy.pkl") rather than
overwriting the raw confusion matrix file, so it's safe to rerun and the
raw confusion matrices are never destroyed.

Usage:
    python convert_confusion_to_accuracy.py
"""

import pickle
import numpy as np
from os import path


def per_class_balanced_accuracy(cms, eps=1e-12):
    """
    Compute balanced accuracy from confusion matrices.

    Args:
        cms: shape (n_folds, n_classes, n_classes)

    Returns:
        balanced_accs: shape (n_classes,) — averaged across folds
    """
    cms = np.array(cms)

    tp = np.diagonal(cms, axis1=1, axis2=2)          # [n_folds, n_classes]
    fn = cms.sum(axis=2) - tp                          # [n_folds, n_classes]
    fp = cms.sum(axis=1) - tp                           # [n_folds, n_classes]
    total = cms.sum(axis=(1, 2))
    tn = total[:, None] - tp - fn - fp

    recall = tp / (tp + fn + eps)
    specificity = tn / (tn + fp + eps)

    balanced_acc_per_fold = (recall + specificity) / 2   # [n_folds, n_classes]
    return balanced_acc_per_fold.mean(axis=0)              # [n_classes]


# ============================================================================
# CONVERT RAW CONFUSION MATRICES TO BALANCED ACCURACY
# ============================================================================

roi_dirs = {
    'V1': '/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_bigT_V1_loss_at_all_T',
    'V4': '/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_bigT_V4_loss_at_all_T',
    'IT': '/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_bigT_IT_loss_at_all_T',

}

for roi_name, roi_path in roi_dirs.items():
    infile = path.join(roi_path, "time_resolved_confusion_matrices.pkl")
    outfile = path.join(roi_path, "balanced_accuracy.pkl")

    print(f"\nProcessing {roi_name}...")
    print(f"  Loading: {infile}")

    with open(infile, 'rb') as f:
        data = pickle.load(f)

    if "confusion_matrices" not in data:
        raise KeyError(
            f"[{roi_name}] '{infile}' has no 'confusion_matrices' key "
            f"(keys found: {list(data.keys())}). Re-run "
            f"compute_confusion_matrices_fixed.py to regenerate the raw "
            f"confusion matrices first."
        )

    confusions = np.asarray(data["confusion_matrices"])   # [folds, time, classes, classes]
    confusion_labels = np.asarray(data["confusion matrix labels"])
    times = np.asarray(data["times"])

    print(f"  Raw shape: {confusions.shape}")

    balanced_accs = []
    for t in range(confusions.shape[1]):
        conf_at_t = confusions[:, t, :, :]
        accs_at_t = per_class_balanced_accuracy(conf_at_t)
        balanced_accs.append(accs_at_t)
    balanced_accs = np.array(balanced_accs)   # [time, classes]

    print(f"  Balanced accuracy shape: {balanced_accs.shape}")
    print(f"  Mean balanced accuracy across classes/times: {balanced_accs.mean():.4f}")
    print(f"  Min: {balanced_accs.min():.4f}, Max: {balanced_accs.max():.4f}")
    print(f"  (chance level for balanced accuracy is always ~0.5, regardless of n_classes)")

    results = {
        'rdms': balanced_accs,   # per-class balanced accuracy, [time, classes]
        'times': times,
        'categories': confusion_labels,
        'n_folds': confusions.shape[0],
    }

    with open(outfile, 'wb') as f:
        pickle.dump(results, f)

    print(f"  ✓ Saved: {outfile}")
    print(f"  ✓ Raw confusion matrices left untouched at: {infile}")

print("\n✓ All ROIs converted with correct balanced accuracy!")