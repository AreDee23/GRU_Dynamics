"""
rdm_sort_utils.py
-----------------
Replicates the lab's get_rdm_design_sort_indices and plot_model_rdm
functionality without requiring macaquethings.

Provides:
  get_sort_indices(meta, categories)  → sort_idx, df_model
  plot_model_rdm(ax, meta, categories)
  sort_rdm(rdm, sort_idx)             → rdm sorted by semantic group
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

META_CSV = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"

# ------------------------------------------------------------------ label tiers
# matches the lab notebook exactly
X_LABEL_TIERS = [
    ("natural", "artificial"),
    ("animate", "inanimate"),
]

Y_LABEL_TIERS = [
    (
        "body_parts",
        "human_face",
        "mammal",
        "non_mammal",
        "fruit",
        "vegetable",
        "other_food",
        "tools",
        "artificial_small_other",
        "vehicles",
        "furniture",
        "outside_large",
    ),
    (
        "human",
        "animal",
        "food",
        "plants",
        "other_natural",
        "artificial_small",
        "artificial_large",
    ),
]

# all semantic columns used for sorting (flat list from both tiers)
SORT_COLUMNS = [col for tier in Y_LABEL_TIERS for col in tier]


def get_sort_indices(meta, categories):
    """Compute sort indices that order categories by semantic group,
    replicating get_rdm_design_sort_indices from macaquethings.

    Sorting strategy: for each category, build a binary vector over
    SORT_COLUMNS (most specific tier first), then lexsort — so categories
    that share the same finest-grained label end up adjacent.

    Parameters
    ----------
    meta       : pd.DataFrame  full stimulus_information.csv
    categories : np.ndarray    category names in original RDM row/col order

    Returns
    -------
    sort_idx  : np.ndarray [n_cats]  indices to reorder categories
    df_model  : pd.DataFrame         semantic binary columns per category
    """
    # one row per category — use first matching image row
    cat_meta = meta.drop_duplicates(subset="category").set_index("category")

    # build df_model: [n_cats, n_semantic_cols]
    all_cols = [c for tier in Y_LABEL_TIERS for c in tier] + \
               [c for tier in X_LABEL_TIERS for c in tier]
    available = [c for c in all_cols if c in meta.columns]

    df_model = pd.DataFrame(index=categories, columns=available, dtype=float)
    for cat in categories:
        if cat in cat_meta.index:
            for col in available:
                df_model.loc[cat, col] = cat_meta.loc[cat].get(col, 0)
        else:
            df_model.loc[cat] = 0

    # sort: primary key = coarsest group (animate/inanimate/natural/artificial)
    # secondary = finer group (human/animal/food etc.)
    # tertiary = finest (body_parts/human_face/mammal etc.)
    # alphabetical within finest group
    def sort_key(cat):
        row = df_model.loc[cat]
        keys = []
        for tier in Y_LABEL_TIERS:   # fine first → coarse last
            tier_vec = [row.get(c, 0) for c in tier]
            # negate so that 1 (member of group) sorts BEFORE 0 (not member)
            keys.append(tuple(-v for v in tier_vec))
        keys.append(cat)   # alphabetical tiebreaker
        return keys

    sorted_cats = sorted(categories, key=sort_key)
    sorted_cats = sorted_cats[::-1]   # reverse so first group = top-left
    sort_idx    = np.array([np.where(categories == c)[0][0] for c in sorted_cats])

    return sort_idx, df_model, np.array(sorted_cats)


def build_model_rdm(df_model, categories):
    """Build the combined model RDM by summing binary outer-product models
    for each semantic column, exactly as in the lab notebook:
        for each col: model = x @ x.T  (1 where both share the label)
        all_models = sum(models) - max(all_models)

    Returns a [n_cats, n_cats] similarity matrix (not distance — more
    negative = more dissimilar, 0 = most similar).
    """
    models = []
    for col in df_model.columns:
        x     = df_model[col].values.astype(float)[:, None]
        model = x @ x.T
        models.append(model)
    models     = np.array(models)
    all_models = models.sum(axis=0)
    all_models = all_models - np.max(all_models)
    return all_models


def sort_rdm(rdm, sort_idx):
    """Reorder RDM rows and columns by sort_idx."""
    return rdm[np.ix_(sort_idx, sort_idx)]


def plot_model_rdm(ax, meta, categories, sort_idx, df_model):
    """Plot the model RDM with semantic group labels matching the lab
    notebook's two-tier label scheme (coarse labels on outer tier,
    fine labels on inner tier).
    """
    all_models = build_model_rdm(df_model, categories)
    all_models = all_models[np.ix_(sort_idx, sort_idx)]

    ax.imshow(all_models, cmap="cividis")
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")

    # sorted category order for label placement
    sorted_cats = categories[sort_idx]
    # rebuild df_model in sorted order
    df_sorted   = df_model.loc[sorted_cats].reset_index(drop=True)

    # --- X-axis labels (top) ---
    x_y_offset_start = 1.01
    x_y_step         = 0.15
    for tier_idx, tier in enumerate(X_LABEL_TIERS):
        y_offset = x_y_offset_start + tier_idx * x_y_step
        for label in tier:
            if label not in df_sorted.columns:
                continue
            vals = df_sorted[label].values
            if vals.sum() == 0:
                continue
            idx = np.where(vals > 0)[0][0]
            ax.text(idx, y_offset, label,
                    ha="left", va="bottom",
                    transform=ax.get_xaxis_transform(),
                    fontsize=10 + (3 * tier_idx), rotation=90)

    # --- Y-axis labels (left) ---
    y_x_offset_start = -0.05
    y_x_step         = -0.25
    for tier_idx, tier in enumerate(Y_LABEL_TIERS):
        x_offset = y_x_offset_start + tier_idx * y_x_step
        for label in tier:
            if label not in df_sorted.columns:
                continue
            vals = df_sorted[label].values
            if vals.sum() == 0:
                continue
            idx = np.where(vals > 0)[0][0]
            ax.text(x_offset, idx, label,
                    ha="right", va="top",
                    transform=ax.get_yaxis_transform(),
                    fontsize=10 + (3 * tier_idx))

    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(axis="both", which="both", length=0)