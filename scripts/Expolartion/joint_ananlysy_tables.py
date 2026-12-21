import os

import numpy as np
import pandas as pd

from semantic_groups import GROUP_ORDER, GROUP_LABELS

# ---- Settings --------------------------------------------------------------
BASE = "/share/klab/danthes/rdaubert/GRU"
# File written by the grouped mean-recall script for the window you want.
# Set this to the all-bins file (e.g. mean_recall_by_category_allbins.csv).
INPUT_CSV = f"{BASE}/results/model_performance/mean_recall_by_category.csv"
OUT_DIR = f"{BASE}/results/model_performance/thesis_tables"

# Window text used in captions. Must match INPUT_CSV.
WINDOW_TEXT = "all time bins"

MODELS = ["IT", "V4", "Joint"]
MODEL_NAMES = {"IT": "IT", "V4": "V4", "Joint": "Joint V4+IT"}
NDEC = 3


# ---- Formatting helpers ----------------------------------------------------

def esc(s):
    """Escape LaTeX special characters in cell text."""
    s = str(s)
    for old, new in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"),
                     ("%", r"\%"), ("#", r"\#")]:
        s = s.replace(old, new)
    return s


def fmt(x, nd=NDEC):
    return f"{x:.{nd}f}" if pd.notna(x) else "--"


def latex_table(header, rows, col_fmt, caption, label, note=None, bold_rows=()):
    """Booktabs table as a string. Rows listed in bold_rows are bolded."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{col_fmt}}}",
        r"\toprule",
        " & ".join(esc(h) for h in header) + r" \\",
        r"\midrule",
    ]
    for i, row in enumerate(rows):
        cells = [esc(c) for c in row]
        if i in bold_rows:
            cells = [rf"\textbf{{{c}}}" for c in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(rf"\par\smallskip\footnotesize {note}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def save(name, header, rows, latex_kwargs):
    """Write a .tex file (booktabs) and a .csv file (plain headers, for Word/Excel)."""
    with open(os.path.join(OUT_DIR, f"{name}.tex"), "w") as f:
        f.write(latex_table(header, rows, **latex_kwargs))
    plain_header = [h.replace("$", "") for h in header]
    pd.DataFrame(rows, columns=plain_header).to_csv(
        os.path.join(OUT_DIR, f"{name}.csv"), index=False)
    print(f"Saved -> {name}.tex and {name}.csv")


# ---- Load and recompute ----------------------------------------------------

def load():
    cats = pd.read_csv(INPUT_CSV)
    missing = set(MODELS + ["group", "category"]) - set(cats.columns)
    if missing:
        raise KeyError(f"Missing columns in {INPUT_CSV}: {missing}")
    if len(cats) != 100:
        print(f"WARNING: expected 100 categories, found {len(cats)}.")
    if cats["category"].duplicated().any():
        raise ValueError("Duplicate categories in input file.")
    # Recompute best model and delta from the raw values.
    # idxmax assigns exact ties to the first model listed (IT, V4, Joint).
    cats["best"] = cats[MODELS].idxmax(axis=1)
    cats["delta"] = cats["Joint"] - cats[["IT", "V4"]].max(axis=1)
    return cats


# ---- Tables ----------------------------------------------------------------

def table_win_counts(cats):
    """Table 1: number of categories where each model is best, by group."""
    header = ["Semantic group", "$n$", "Joint V4+IT best", "IT best", "V4 best"]
    rows = []
    for g in GROUP_ORDER:
        sub = cats[cats["group"] == g]
        if sub.empty:
            continue
        rows.append([GROUP_LABELS[g], len(sub),
                     int((sub["best"] == "Joint").sum()),
                     int((sub["best"] == "IT").sum()),
                     int((sub["best"] == "V4").sum())])
    rows.append(["Total", len(cats),
                 int((cats["best"] == "Joint").sum()),
                 int((cats["best"] == "IT").sum()),
                 int((cats["best"] == "V4").sum())])
    rows = [[str(c) for c in r] for r in rows]
    save("table1_win_counts", header, rows,
         dict(col_fmt="lrrrr",
              caption=(f"Number of categories in which each model had the highest mean "
                       f"recall ({WINDOW_TEXT}), by semantic group."),
              label="tab:win_counts",
              note="Ties are assigned to the first model listed (IT, V4, Joint). "
                   "Chance level is 0.01.",
              bold_rows=(len(rows) - 1,)))


def table_group_means(cats):
    """Table 2: mean recall per group for each model, and mean joint advantage."""
    header = ["Semantic group", "$n$", "IT", "V4", "Joint V4+IT", "Joint $-$ best single"]
    rows = []
    for g in GROUP_ORDER:
        sub = cats[cats["group"] == g]
        if sub.empty:
            continue
        rows.append([GROUP_LABELS[g], str(len(sub)),
                     fmt(sub["IT"].mean()), fmt(sub["V4"].mean()),
                     fmt(sub["Joint"].mean()), fmt(sub["delta"].mean())])
    rows.append(["All categories", str(len(cats)),
                 fmt(cats["IT"].mean()), fmt(cats["V4"].mean()),
                 fmt(cats["Joint"].mean()), fmt(cats["delta"].mean())])
    save("table2_group_means", header, rows,
         dict(col_fmt="lrrrrr",
              caption=(f"Mean category recall by semantic group ({WINDOW_TEXT}). "
                       "Values are averages across categories within each group."),
              label="tab:group_means",
              note="Joint $-$ best single is the mean over categories of Joint minus "
                   "the better of IT and V4.",
              bold_rows=(len(rows) - 1,)))


def table_per_category(cats):
    """Table 3 (appendix): per-category mean recall for all models."""
    header = ["Category", "Group", "IT", "V4", "Joint V4+IT", "Joint $-$ best single", "Best"]
    rows = []
    for g in GROUP_ORDER:
        sub = cats[cats["group"] == g].sort_values("category")
        for _, r in sub.iterrows():
            rows.append([r["category"], GROUP_LABELS[g],
                         fmt(r["IT"]), fmt(r["V4"]), fmt(r["Joint"]),
                         fmt(r["delta"]), MODEL_NAMES[r["best"]]])
    save("table3_per_category", header, rows,
         dict(col_fmt="llrrrrl",
              caption=(f"Mean recall for each category ({WINDOW_TEXT}), grouped by "
                       "semantic group. Chance level is 0.01."),
              label="tab:per_category",
              note="Best is the model with the highest mean recall for that category."))


# ---- Main ------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cats = load()
    table_win_counts(cats)
    table_group_means(cats)
    table_per_category(cats)
    print(f"\nWindow: {WINDOW_TEXT}")
    print(f"Totals: joint best {(cats['best'] == 'Joint').sum()}, "
          f"IT best {(cats['best'] == 'IT').sum()}, "
          f"V4 best {(cats['best'] == 'V4').sum()} (sum {len(cats)})")


if __name__ == "__main__":
    main()