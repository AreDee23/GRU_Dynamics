"""
1vsAllAnalysis.py
-----------------
Semantic group analysis of per-category recall from GRU decoders (V1, V4, IT).

Reads the 'rdms' key of each results pickle, which holds per-category recall
with shape [n_times, n_categories]. Group curves are the mean recall over the
categories in each semantic group, with SEM across group members as the band.

Chance level for per-category recall in a 100-way task is 1 / n_categories (0.01).

Usage:
    python 1vsAllAnalysis.py

Output:
    /share/klab/danthes/rdaubert/GRU/results/1vsAllAnalysis/
"""

import glob
import os
import pickle as pkl
from os import path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================


MODELS_TO_ANALYZE = {
    "loss_at_all_T (-50-350ms)": "monkeyF_rnn_lfp_-50-350_loss_at_all_TS",
    "loss_at_last_T (-50-350ms)": "monkeyF_rnn_lfp_-50-350_loss_at_last_TS",
}

ROOT = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding"
MONKEY = "monkeyF"
OUTPUT_DIR = "/share/klab/danthes/rdaubert/GRU/results/1vsAllAnalysis"
METADATA_PATH = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"

ROIS = ["V1", "V4", "IT"]
REQUIRED_KEYS = ("rdms", "times", "categories", "n_folds")
EARLY_WINDOW_MS = 100          # "early" = times < this value

GROUP_COLORS = {
    "mammals": "#c0392b",
    "humans": "#e67e22",
    "human_face": "#8e44ad",
    "non_mammal_animals": "#f39c12",
    "fruits": "#3498db",
    "vegetables": "#2980b9",
    "other_food": "#1abc9c",
    "plants": "#27ae60",
    "natural_other": "#16a085",
    "vehicles": "#9b59b6",
    "furniture": "#7f8c8d",
    "tools": "#34495e",
}
EXTRA_CATEGORIES = ["zebra", "helicopter", "cucumber", "stick", "coat_rack"]
EXTRA_COLORS = {                      # distinct from the group colours above
    "zebra":      "#e91e63",          # pink
    "helicopter": "#00bcd4",          # cyan
    "cucumber":   "#8bc34a",          # lime green
    "stick":      "#795548",          # brown
    "coat_rack":  "#ff5722",          # deep orange-red
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================================
# HELPERS
# ============================================================================

def resolve_run_dir(model_prefix_or_full, roi):
    """Return the run directory for a model and ROI."""
    suffix = f"_{roi}"
    name = model_prefix_or_full if model_prefix_or_full.endswith(suffix) \
        else f"{model_prefix_or_full}{suffix}"
    return path.join(ROOT, name)


def load_results(run_dir):
    """Load exactly one results pickle from run_dir. Returns None on failure."""
    pkl_files = sorted(glob.glob(path.join(run_dir, "*.pkl")))
    if len(pkl_files) == 0:
        print(f"  ✗ no .pkl found in {run_dir}")
        return None
    if len(pkl_files) > 1:
        print(f"  ✗ {len(pkl_files)} .pkl files in {run_dir}, expected one. "
              f"Files: {[path.basename(f) for f in pkl_files]}")
        return None

    with open(pkl_files[0], "rb") as f:
        results = pkl.load(f)

    missing = [k for k in REQUIRED_KEYS if k not in results]
    if missing:
        print(f"  ✗ missing keys {missing} in {path.basename(pkl_files[0])}")
        return None
    return results


def build_semantic_groups(meta):
    def cats(mask):
        return sorted(meta.loc[mask, "category"].unique().tolist())

    groups = {
        "mammals": cats((meta["mammal"] == 1) & (meta["human"] == 0)),
        "humans": cats(meta["human"] == 1),
        "human_face": cats(meta["human_face"] == 1),
        "non_mammal_animals": cats((meta["animal"] == 1) & (meta["mammal"] == 0)),
        "fruits": cats(meta["fruit"] == 1),
        "vegetables": cats(meta["vegetable"] == 1),
        "other_food": cats((meta["food"] == 1) & (meta["fruit"] == 0) & (meta["vegetable"] == 0)),
        "plants": cats((meta["plants"] == 1) & (meta["food"] == 0)),
        "natural_other": cats((meta["natural"] == 1) & (meta["food"] == 0)
                              & (meta["plants"] == 0) & (meta["animate"] == 0)),
        "vehicles": cats(meta["vehicles"] == 1),
        "furniture": cats(meta["furniture"] == 1),
        "tools": cats(meta["tools"] == 1),
    }
    groups = {k: v for k, v in groups.items() if len(v) > 0}

    known = set(meta["category"].unique())
    for cat in EXTRA_CATEGORIES:
        if cat in known:
            groups[f"cat:{cat}"] = [cat]
        else:
            print(f"  ⚠ extra category '{cat}' not in metadata, skipped")
    return groups


def group_curves(data, groups, roi_label):
    """
    For each group: mean recall over members at every timepoint, SEM across members.
    Returns {group: {'mean': [n_times], 'sem': [n_times], 'n': int, 'members': list}}.
    """
    labels = [str(c) for c in data["labels"]]
    label_to_idx = {c: i for i, c in enumerate(labels)}
    out = {}

    for group, cats in groups.items():
        idx = [label_to_idx[c] for c in cats if c in label_to_idx]
        missing = [c for c in cats if c not in label_to_idx]
        if missing:
            print(f"  ⚠ {roi_label} / {group}: not found in results: {missing}")
        if not idx:
            continue

        g = data["accs"][:, idx]                       # [n_times, n_members]
        n = len(idx)
        mean = g.mean(axis=1)
        sem = g.std(axis=1, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
        out[group] = {"mean": mean, "sem": sem, "n": n, "members": [labels[i] for i in idx]}
    return out


# ============================================================================
# 1. LOAD METADATA AND GROUPS
# ============================================================================

print("=" * 80)
print("Semantic group analysis: GRU decoders (per-category recall)")
print("=" * 80)

meta = pd.read_csv(METADATA_PATH)
print(f"✓ Metadata: {len(meta)} rows")
semantic_groups = build_semantic_groups(meta)
print(f"✓ {len(semantic_groups)} groups/categories defined")

# ============================================================================
# 2. LOAD GRU DECODER RESULTS
# ============================================================================

print("\n" + "=" * 80)
print("LOADING GRU DECODERS")
print("=" * 80)

all_model_data = {}   # all_model_data[model_label][roi] = {times, labels, accs, n_folds, chance}

for model_label, model_prefix in MODELS_TO_ANALYZE.items():
    print(f"\n{model_label}:")
    all_model_data[model_label] = {}

    for roi in ROIS:
        run_dir = resolve_run_dir(model_prefix, roi)
        results = load_results(run_dir)
        if results is None:
            print(f"  ✗ {roi}: skipped")
            continue

        accs = np.asarray(results["rdms"])              # per-category recall [n_times, n_cats]
        times = np.asarray(results["times"], dtype=float)
        labels = np.asarray(results["categories"]).astype(str)

        if accs.ndim != 2 or accs.shape[0] != len(times) or accs.shape[1] != len(labels):
            print(f"  ✗ {roi}: shape mismatch: accs {accs.shape}, "
                  f"times {len(times)}, categories {len(labels)}")
            continue

        all_model_data[model_label][roi] = {
            "times": times,
            "labels": labels,
            "accs": accs,
            "n_folds": results["n_folds"],
            "chance": 1.0 / len(labels),
        }
        print(f"  ✓ {roi}: recall {accs.shape}, chance = {1.0 / len(labels):.3f}")

if not any(all_model_data.values()):
    raise SystemExit("✗ No data loaded.")

# ============================================================================
# 3. SUMMARY TABLE
# ============================================================================

print("\n" + "=" * 80)
print("COMPUTING SEMANTIC GROUP METRICS")
print("=" * 80)

rows = []
curves = {}   # curves[model_label][roi] = group_curves output

for model_label, model_data in all_model_data.items():
    curves[model_label] = {}
    for roi, data in model_data.items():
        gc = group_curves(data, semantic_groups, f"{model_label} / {roi}")
        curves[model_label][roi] = gc
        times = data["times"]

        for group, c in gc.items():
            peak_idx = int(np.argmax(c["mean"]))
            early = times < EARLY_WINDOW_MS
            rows.append({
                "Model": model_label,
                "ROI": roi,
                "Group": group,
                "N categories": c["n"],
                "Chance": data["chance"],
                "Peak recall": c["mean"][peak_idx],
                "Peak time (ms)": times[peak_idx],
                "Mean recall": c["mean"].mean(),
                f"Early recall (<{EARLY_WINDOW_MS}ms)":
                    c["mean"][early].mean() if early.any() else np.nan,
                "Members": ", ".join(c["members"]),
            })

df_results = pd.DataFrame(rows)
csv_path = path.join(OUTPUT_DIR, f"{MONKEY}_GRU_semantic_results.csv")
df_results.to_csv(csv_path, index=False)
print(f"✓ Saved: {csv_path}")

# ============================================================================
# 4. PLOTS: recall curves per semantic group
# ============================================================================

print("\nGenerating plots...")

for model_label, model_curves in curves.items():
    if not model_curves:
        continue

    # Shared y-limits for all ROIs of this model, based on mean ± SEM
    lo_vals, hi_vals, chance_vals = [], [], []
    for roi, gc in model_curves.items():
        chance_vals.append(all_model_data[model_label][roi]["chance"])
        for c in gc.values():
            lo_vals.append(c["mean"] - c["sem"])
            hi_vals.append(c["mean"] + c["sem"])

    lo, hi = np.concatenate(lo_vals).min(), np.concatenate(hi_vals).max()
    pad = 0.05 * (hi - lo) if hi > lo else 0.01
    y_lo = max(0.0, min(lo - pad, min(chance_vals) - pad))
    y_hi = min(1.0, hi + pad)

    rois_present = [r for r in ROIS if r in model_curves]
    fig, axes = plt.subplots(1, len(ROIS), figsize=(6 * len(ROIS), 5.5), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, roi in zip(axes, ROIS):
        if roi not in model_curves:
            ax.set_visible(False)
            continue

        data = all_model_data[model_label][roi]
        times = data["times"]

        for group, c in model_curves[roi].items():
            is_extra = group.startswith("cat:")
            if is_extra:
                color = EXTRA_COLORS.get(group[len("cat:"):], "#999999")
            else:
                color = GROUP_COLORS.get(group, "#999999")
            ax.plot(times, c["mean"], color=color,
                    linewidth=1.6 if is_extra else 2.2,
                    linestyle="--" if is_extra else "-",
                    alpha=0.9, label=f"{group} (n={c['n']})")
            if not is_extra:  # single categories have no between-member spread
                ax.fill_between(times, c["mean"] - c["sem"], c["mean"] + c["sem"],
                                color=color, alpha=0.12, linewidth=0)

    axes[0].set_ylabel("Recall (per category)")
    handles, labels_ = axes[rois_present.index(rois_present[0]) if False else
                           ROIS.index(rois_present[0])].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="center left", bbox_to_anchor=(1.0, 0.5),
               fontsize=9, frameon=False)
    fig.suptitle(f"{MONKEY}: {model_label}, semantic group recall (band = SEM across members)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()

    safe_name = (model_label.replace(" ", "_").replace("(", "").replace(")", "")
                 .replace("-", "_").replace(",", ""))
    fig_path = path.join(OUTPUT_DIR, f"{MONKEY}_{safe_name}_semantic_groups.png")
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved: {fig_path}")

# ============================================================================
# DONE
# ============================================================================

print("\n" + "=" * 80)
print(f"✓ Complete. Results saved to: {OUTPUT_DIR}/")
print("=" * 80)