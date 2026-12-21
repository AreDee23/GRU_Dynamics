import os
from os import path
import pickle
import numpy as np
from scipy.stats import rankdata, spearmanr
from scipy.spatial.distance import squareform
from tqdm import tqdm

from macaquethings.plotting.default_styles import *
from macaquethings.data_util.load_data import get_channel_masks
from macaquethings.rdm_util import get_rdm_design_sort_indices

import matplotlib.pyplot as plt
import seaborn as sns

figure_style()

# ============================================================================
# CONFIG: ABSOLUTE PATHS
# ============================================================================

# CHOOSE YOUR RDM FILE:
rdmpath = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_bigT_IT/monkeyF-labels_category-sessions_0_1_2_3_4_5-rois_3-arrays_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_16-baseline_0-standardize_1-lfp-temporal_diff_False-shuffle_time_False-avg_input_False-avg_input_n_steps_None-config_rnn_decoder_config.pkl"
# rdmpath = "/share/klab/danthes/rdaubert/GRU/results/rdms/V1_rdms_restandardized.pkl"
# rdmpath = "/share/klab/danthes/rdaubert/GRU/results/rdms/V4_rdms_restandardized.pkl"
# rdmpath = "/share/klab/danthes/rdaubert/GRU/results/rdms/default_GRU_hidden_fold0_rdms.pkl"

savedir = "/share/klab/danthes/rdaubert/GRU/scripts/Visualizations/Vis_results/rdm_1vs_all_decodability"
os.makedirs(savedir, exist_ok=True)

print(f"Loading RDM from: {rdmpath}")
print(f"Saving results to: {savedir}\n")

# ============================================================================
# LOAD RDM DATA
# ============================================================================

with open(rdmpath, 'rb') as f:
    rdm_data = pickle.load(f)

time = rdm_data["times"]  # or "time" depending on format
rdms = rdm_data["rdms"]  # shape: [n_time, n_cat, n_cat]
n_time, n_cat, _ = rdms.shape

print(f"✓ RDM shape: {rdms.shape}")
print(f"✓ Time points: {len(time)} from {time[0]:.0f}ms to {time[-1]:.0f}ms")
print(f"✓ Categories: {n_cat}")


# ============================================================================
# COMPUTE 1-VS-ALL DECODABILITY
# ============================================================================

def compute_1vsall_decodability(rdms, metric='discriminability'):
    """
    Compute 1-vs-All decodability for each category at each timepoint.

    Args:
        rdms: [n_time, n_cat, n_cat] RDM array
        metric: 'discriminability' or 'snr'

    Returns:
        decodability: [n_time, n_cat] array of decodability scores
    """
    n_time, n_cat, _ = rdms.shape
    decodability = np.zeros((n_time, n_cat))

    for t in tqdm(range(n_time), desc="Computing 1-vs-All decodability"):
        rdm = rdms[t]  # [n_cat, n_cat]

        for cat in range(n_cat):
            # Get distances from this category to all others
            dists_to_others = rdm[cat, :]

            if metric == 'discriminability':
                # Separability: mean between-cat distance
                between_cat_dist = np.mean(dists_to_others[np.arange(n_cat) != cat])
                decodability[t, cat] = between_cat_dist

            elif metric == 'snr':
                # Signal-to-noise: between-cat distances / within-cat noise
                between_cat_dist = np.mean(dists_to_others[np.arange(n_cat) != cat])
                within_cat_dist = np.std(dists_to_others[np.arange(n_cat) != cat])

                if within_cat_dist > 0:
                    decodability[t, cat] = between_cat_dist / within_cat_dist
                else:
                    decodability[t, cat] = 0.0

    return decodability


decodability = compute_1vsall_decodability(rdms, metric='discriminability')
print(f"\n✓ Decodability shape: {decodability.shape}\n")

# ============================================================================
# VISUALIZE: HEATMAP (Time × Category)
# ============================================================================

filename = path.basename(rdmpath)[:-4]

plt.figure(figsize=(HALF_PANEL_SIZE[0], HALF_PANEL_SIZE[0] * 1.5))
im = plt.imshow(decodability.T, aspect='auto', cmap='hot', origin='lower')
plt.xlabel('Time (ms)')
plt.ylabel('Category')
plt.colorbar(im, label='Decodability (mean between-cat distance)')

xtick_idx = np.arange(0, len(time), max(1, len(time) // 10))
plt.xticks(ticks=xtick_idx, labels=[f"{time[i]:.0f}" for i in xtick_idx], rotation=45)

plt.title(f'1-vs-All Decodability\n{filename}')
plt.tight_layout()
plt.savefig(path.join(savedir, filename + "_1vsall_heatmap.svg"), dpi=300)
print(f"✓ Saved heatmap")
plt.show()

# ============================================================================
# VISUALIZE: TIMECOURSE (Time × Decodability, grouped by category)
# ============================================================================

peak_decodability = np.max(decodability, axis=0)
sorted_cats = np.argsort(-peak_decodability)

plt.figure(figsize=(THIRD_WIDTH, THIRD_WIDTH / 2))

for cat_idx in sorted_cats[:20]:
    plt.plot(time, decodability[:, cat_idx], label=f'Cat {cat_idx}', alpha=0.7)

plt.xlabel('Time (ms)')
plt.ylabel('Decodability')
plt.title(f'Top 20 Most Decodable Categories\n{filename}')
plt.legend(fontsize=8, ncol=2, loc='best')
plt.tight_layout()
plt.savefig(path.join(savedir, filename + "_1vsall_timecourse_top20.svg"), dpi=300)
print(f"✓ Saved timecourse")
plt.show()

# ============================================================================
# VISUALIZE: MEAN DECODABILITY OVER TIME
# ============================================================================

mean_decodability = np.mean(decodability, axis=1)
std_decodability = np.std(decodability, axis=1)

plt.figure(figsize=(THIRD_WIDTH, THIRD_WIDTH / 2))
plt.plot(time, mean_decodability, 'b-', linewidth=2, label='Mean decodability')
plt.fill_between(time,
                 mean_decodability - std_decodability,
                 mean_decodability + std_decodability,
                 alpha=0.3, label='±1 std')
plt.xlabel('Time (ms)')
plt.ylabel('Mean Decodability Across Categories')
plt.title(f'Population Decodability Over Time\n{filename}')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(path.join(savedir, filename + "_1vsall_mean_timecourse.svg"), dpi=300)
print(f"✓ Saved mean timecourse")
plt.show()

# ============================================================================
# SUMMARY STATISTICS
# ============================================================================

print("\n" + "=" * 60)
print("1-VS-ALL DECODABILITY SUMMARY")
print("=" * 60)
print(f"Mean decodability per timepoint:")
print(f"  Peak: {np.max(mean_decodability):.4f} at {time[np.argmax(mean_decodability)]:.0f}ms")
print(f"  Min:  {np.min(mean_decodability):.4f} at {time[np.argmin(mean_decodability)]:.0f}ms")
print(f"\nTop 10 most decodable categories:")
for i, cat_idx in enumerate(sorted_cats[:10]):
    print(f"  {i + 1}. Cat {cat_idx}: {peak_decodability[cat_idx]:.4f}")
print("=" * 60 + "\n")

# ============================================================================
# SAVE RESULTS
# ============================================================================

results = {
    'decodability': decodability,
    'time': time,
    'peak_decodability': peak_decodability,
    'sorted_cats': sorted_cats,
    'mean_decodability': mean_decodability,
    'std_decodability': std_decodability,
}

with open(path.join(savedir, filename + "_1vsall_results.pkl"), 'wb') as f:
    pickle.dump(results, f)

print(f"✓ Results saved to {savedir}/")