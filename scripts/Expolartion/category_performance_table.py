"""
category_performance_table.py
-----------------------------
Per-category recall table for the loss_at_all_T GRU decoders (V1, V4, IT).

For each category and ROI:
  - mean recall over WINDOW_MS
  - peak recall and its latency (ms)
  - rank within the ROI (1 = highest mean recall)

Reads the 'rdms' key (per-category recall, [n_times, n_categories]) and
'times' / 'categories' from each results pickle.

Outputs (in OUTPUT_DIR):
  category_performance_loss_at_all_T.csv
  category_performance_loss_at_all_T.tex   (supplementary table body)
"""

import glob
import os
import pickle as pkl
from os import path

import numpy as np
import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================

RUN_PREFIX = "monkeyF_rnn_lfp_-50-350_loss_at_all_TS"
ROIS = ["V1", "V4", "IT"]
ROOT = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding"
METADATA_PATH = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"
OUTPUT_DIR = "/share/klab/danthes/rdaubert/GRU/results/1vsAllAnalysis"

WINDOW_MS = (50, 340)       # analysis window; data end at 340 ms
CHANCE = 0.01

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================================
# HELPERS
# ============================================================================

def load_recall(roi):
    """Return (times, recall [n_times, n_cats], categories) for one ROI."""
    run_dir = path.join(ROOT, f"{RUN_PREFIX}_{roi}")
    files = sorted(glob.glob(path.join(run_dir, "*.pkl")))
    if len(files) != 1:
        raise FileNotFoundError(f"{run_dir}: found {len(files)} .pkl files, expected 1")
    with open(files[0], "rb") as f:
        r = pkl.load(f)

    times = np.asarray(r["times"], dtype=float).ravel()
    recall = np.asarray(r["rdms"], dtype=float)
    cats = np.asarray(r["categories"]).astype(str)
    if recall.shape != (len(times), len(cats)):
        raise ValueError(f"{roi}: recall {recall.shape} does not match "
                         f"times {len(times)} x categories {len(cats)}")
    return times, recall, cats


def category_groups(meta):
    """Map each category to the semantic groups it belongs to (can be several)."""
    masks = {
        "mammals": (meta["mammal"] == 1) & (meta["human"] == 0),
        "humans": meta["human"] == 1,
        "human_face": meta["human_face"] == 1,
        "non_mammal_animals": (meta["animal"] == 1) & (meta["mammal"] == 0),
        "fruits": meta["fruit"] == 1,
        "vegetables": meta["vegetable"] == 1,
        "other_food": (meta["food"] == 1) & (meta["fruit"] == 0) & (meta["vegetable"] == 0),
        "plants": (meta["plants"] == 1) & (meta["food"] == 0),
        "natural_other": (meta["natural"] == 1) & (meta["food"] == 0)
                         & (meta["plants"] == 0) & (meta["animate"] == 0),
        "vehicles": meta["vehicles"] == 1,
        "furniture": meta["furniture"] == 1,
        "tools": meta["tools"] == 1,
    }
    out = {}
    for name, mask in masks.items():
        for cat in meta.loc[mask, "category"].unique():
            out.setdefault(str(cat), []).append(name)
    return {c: ", ".join(sorted(g)) for c, g in out.items()}


# ============================================================================
# 1. LOAD
# ============================================================================

print("=" * 80)
print(f"Per-category performance: {RUN_PREFIX}")
print("=" * 80)

loaded = {}
for roi in ROIS:
    try:
        loaded[roi] = load_recall(roi)
        t = loaded[roi][0]
        print(f"  ✓ {roi}: {loaded[roi][1].shape}, times {t.min():.0f}..{t.max():.0f} ms")
    except Exception as e:
        print(f"  ✗ {roi}: {e}")

if not loaded:
    raise SystemExit("No ROI loaded.")

# Only categories present in every loaded ROI
common = sorted(set.intersection(*[set(v[2]) for v in loaded.values()]))
if not common:
    raise SystemExit("No categories shared across ROIs.")
print(f"\n{len(common)} categories shared across {list(loaded)}")

# ============================================================================
# 2. PER-CATEGORY METRICS
# ============================================================================

meta = pd.read_csv(METADATA_PATH)
groups = category_groups(meta)

rows = {cat: {"category": cat, "groups": groups.get(cat, "")} for cat in common}

for roi, (times, recall, cats) in loaded.items():
    win = (times >= WINDOW_MS[0]) & (times <= WINDOW_MS[1])
    idx = {c: i for i, c in enumerate(cats)}
    for cat in common:
        series = recall[:, idx[cat]]
        peak_i = int(np.argmax(series))
        rows[cat][f"{roi} mean"] = series[win].mean()
        rows[cat][f"{roi} peak"] = series[peak_i]
        rows[cat][f"{roi} peak (ms)"] = times[peak_i]

df = pd.DataFrame(rows.values())

# Rank within each ROI by window mean (1 = highest)
for roi in loaded:
    df[f"{roi} rank"] = df[f"{roi} mean"].rank(ascending=False, method="min").astype(int)

# Sort by IT if present, else by the first ROI
sort_roi = "IT" if "IT" in loaded else list(loaded)[0]
df = df.sort_values(f"{sort_roi} mean", ascending=False).reset_index(drop=True)

col_order = ["category", "groups"]
for roi in ROIS:
    if roi in loaded:
        col_order += [f"{roi} mean", f"{roi} peak", f"{roi} peak (ms)", f"{roi} rank"]
df = df[col_order]

csv_path = path.join(OUTPUT_DIR, "category_performance_loss_at_all_T.csv")
df.to_csv(csv_path, index=False, float_format="%.3f")
print(f"\n✓ Saved: {csv_path}")

# ============================================================================
# 3. LATEX (supplementary table body)
# ============================================================================

def tex_escape(s):
    return str(s).replace("_", r"\_").replace("&", r"\&")


roi_cols = [r for r in ROIS if r in loaded]
header = ["Category", "Groups"] + sum([[f"{r} mean", f"{r} peak", f"{r} (ms)"] for r in roi_cols], [])
spec = "ll" + "rrr" * len(roi_cols)

lines = [
    r"\begin{table}[p]",
    r"\centering",
    rf"\caption{{Per-category recall for the loss-at-all-timesteps model, averaged over "
    rf"{WINDOW_MS[0]}--{WINDOW_MS[1]}\,ms. Peak is the maximum recall over time and the "
    rf"latency of that peak. Chance is {CHANCE}.}}",
    r"\label{tab:category_performance}",
    r"\small",
    rf"\begin{{tabular}}{{{spec}}}",
    r"\toprule",
    " & ".join(tex_escape(h) for h in header) + r" \\",
    r"\midrule",
]
for _, r in df.iterrows():
    cells = [tex_escape(r["category"]), tex_escape(r["groups"])]
    for roi in roi_cols:
        cells += [f"{r[f'{roi} mean']:.3f}", f"{r[f'{roi} peak']:.3f}",
                  f"{r[f'{roi} peak (ms)']:.0f}"]
    lines.append(" & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

tex_path = path.join(OUTPUT_DIR, "category_performance_loss_at_all_T.tex")
with open(tex_path, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"✓ Saved: {tex_path}")

print("\n" + "=" * 80)
print(df.head(10).to_string(index=False))
print("=" * 80)