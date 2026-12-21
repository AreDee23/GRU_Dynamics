"""
semantic_groups.py
-------------------
Maps categories to 6 semantic groups (closest available match to the
6-group scheme in the reference figure: Human Body / Human Face / Animal
Body / Animal Face / Inanimate Natural / Inanimate Manmade).


    1. Body parts          body_parts == 1
    2. Human face           human_face == 1
    3. Mammal                mammal == 1          (proxy for "animal-like")
    4. Non-mammal animal    non_mammal == 1
    5. Inanimate natural     natural == 1 and animate == 0
    6. Inanimate manmade     artificial == 1


"""

import numpy as np
import pandas as pd

GROUP_ORDER = [
    "body_parts",
    "human_face",
    "mammal",
    "non_mammal",
    "inanimate_natural",
    "inanimate_manmade",
    "other",
]

GROUP_LABELS = {
    "body_parts"        : "Body Parts",
    "human_face"         : "Human Face",
    "mammal"              : "Mammal",
    "non_mammal"          : "Non-mammal Animal",
    "inanimate_natural"   : "Inanimate Natural",
    "inanimate_manmade"   : "Inanimate Manmade",
    "other"               : "Other",
}

# colors chosen to be distinguishable, loosely following the reference figure's palette
GROUP_COLORS = {
    "body_parts"        : "#E8A03C",   # orange
    "human_face"         : "#8B3A1A",   # dark brown/red
    "mammal"              : "#F2C46D",   # light gold
    "non_mammal"          : "#C8501E",   # burnt orange/red
    "inanimate_natural"   : "#3A7CA5",   # blue
    "inanimate_manmade"   : "#8FBFA8",   # sage green
    "other"               : "#AAAAAA",   # gray fallback
}


def get_category_groups(meta: pd.DataFrame, categories: np.ndarray):
    """Assign each category (in the given order) to one of the 6 semantic groups.

  """
    # one row per category — take the first matching row (all images of a
    # category share the same semantic flags)
    cat_meta = meta.drop_duplicates(subset="category").set_index("category")

    groups = []
    for cat in categories:
        if cat not in cat_meta.index:
            groups.append("other")
            continue
        row = cat_meta.loc[cat]

        if row.get("body_parts", 0) == 1:
            groups.append("body_parts")
        elif row.get("human_face", 0) == 1:
            groups.append("human_face")
        elif row.get("mammal", 0) == 1:
            groups.append("mammal")
        elif row.get("non_mammal", 0) == 1:
            groups.append("non_mammal")
        elif row.get("natural", 0) == 1 and row.get("animate", 0) == 0:
            groups.append("inanimate_natural")
        elif row.get("artificial", 0) == 1:
            groups.append("inanimate_manmade")
        else:
            groups.append("other")

    groups = np.array(groups)

    # report group sizes
    print("Semantic group assignment:")
    for g in GROUP_ORDER:
        n = (groups == g).sum()
        if n > 0:
            print(f"  {GROUP_LABELS[g]:22s}: {n} categories")

    return groups


def colors_for_groups(groups: np.ndarray):
    """Map an array of group keys to an array of hex colors."""
    return np.array([GROUP_COLORS[g] for g in groups])
