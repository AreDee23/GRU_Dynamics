import numpy as np
import matplotlib.pyplot as plt
import pickle
import pandas as pd
from scipy.spatial.distance import squareform
import os

# === CONFIG ===
RESULTS_DIR = "/share/klab/danthes/rdaubert/GRU/results/rdms"
META_CSV = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"
ROI_FILE = "V1_rdms_restandardized.pkl"  # Pick one ROI to test


def debug():
    # 1. Load Brain Data
    with open(os.path.join(RESULTS_DIR, ROI_FILE), 'rb') as f:
        brain_data = pickle.load(f)

    # Take one timepoint in the middle of the response
    t_idx = len(brain_data['times']) // 2
    brain_rdm = brain_data['rdms'][t_idx]
    categories = brain_data['categories']

    # 2. Create a simple Animacy Model RDM
    meta_df = pd.read_csv(META_CSV)
    # Create map: category_name -> animacy_value
    meta_map = meta_df.groupby('category')['animate'].first().to_dict()

    # Ensure we use the EXACT order of categories from the brain pkl
    vals = np.array([meta_map.get(cat, 0) for cat in categories])
    model_rdm = (vals[:, None] != vals[None, :]).astype(float)

    # 3. Visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    im0 = axes[0].imshow(brain_rdm, cmap='viridis')
    axes[0].set_title(f"Brain RDM (t={t_idx})")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(model_rdm, cmap='viridis')
    axes[1].set_title("Animacy Model RDM")
    plt.colorbar(im1, ax=axes[1])

    plt.savefig("debug_alignment.png")
    print("Saved debug_alignment.png. Please look at it!")

    # 4. Correlation check
    # Flatten upper triangles
    triu_idx = np.triu_indices(len(categories), k=1)
    brain_vec = brain_rdm[triu_idx]
    model_vec = model_rdm[triu_idx]

    corr = np.corrcoef(brain_vec, model_vec)[0, 1]
    print(f"Pearson Correlation between Brain and Model: {corr:.4f}")


if __name__ == "__main__":
    debug()