import pickle
import numpy as np
import pandas as pd
import os
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def find_peak_category_accuracy(results_dict, roi_name):
    """
    Calculates the maximum recall achieved for each category across all timepoints.
    """
    if 'rdms' not in results_dict or 'categories' not in results_dict:
        print(f"Error: 'rdms' or 'categories' key missing in results for {roi_name}.")
        return [], None

    rdms = results_dict['rdms']
    peak_scores = np.max(rdms, axis=0)
    category_names = results_dict['categories']

    return category_names, pd.Series(peak_scores, index=category_names)


def plot_peak_category_comparison_three(peaks_it, peaks_v4, peaks_mm):
    """
    Bar chart comparing peak recall across IT, V4, and Multimodal.
    """
    if peaks_it is None or peaks_v4 is None or peaks_mm is None:
        print("Cannot plot: One or more peak data structures are missing.")
        return

    comparison_df = pd.DataFrame({
        'IT_Peak': peaks_it,
        'V4_Peak': peaks_v4,
        'Multimodal_Peak': peaks_mm
    }).dropna()

    if comparison_df.empty:
        print("🚨 ERROR: Comparison DataFrame is EMPTY after alignment. Cannot plot.")
        return

    print("\n--- DEBUG DATA CHECK (Bar Chart) ---")
    print(comparison_df.head())

    categories = comparison_df.index

    plt.figure(figsize=(20, 8))
    bar_width = 0.25
    index = np.arange(len(categories))

    plt.bar(index - bar_width, comparison_df['IT_Peak'], bar_width,
            label='IT Peak Recall', color='#004D99')
    plt.bar(index, comparison_df['V4_Peak'], bar_width,
            label='V4 Peak  Recall', color='#FF8C00')
    plt.bar(index + bar_width, comparison_df['Multimodal_Peak'], bar_width,
            label='V4_IT Peak Recall', color='#228B22')

    plt.xlabel("Semantic Category", fontsize=14)
    plt.ylabel("Maximum Recall Score", fontsize=14)
    plt.title("Peak Categorical Performance Comparison: IT vs V4 vs Joint V4_IT", fontsize=16, pad=20)
    plt.xticks(index, categories, rotation=60, ha="right")
    plt.legend(fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    save_path = "/share/klab/danthes/rdaubert/GRU/results/model_performance/peak_category_comparison_IT_V4_joint_concatenated.png"
    plt.savefig(save_path)
    print(f"\n✅ Bar plot saved to: {save_path}")
    plt.close()


def plot_scatter_comparison_three(peaks_it, peaks_v4, peaks_mm):
    """
    Creates three scatter plots: IT vs V4, IT vs MM, V4 vs MM.
    """
    if peaks_it is None or peaks_v4 is None or peaks_mm is None:
        print("Cannot plot: One or more peak data structures are missing.")
        return

    comparison_df = pd.DataFrame({
        'IT_Peak': peaks_it,
        'V4_Peak': peaks_v4,
        'MM_Peak': peaks_mm
    }).dropna()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # --- Plot 1: IT vs V4 ---
    axes[0].scatter(comparison_df['V4_Peak'], comparison_df['IT_Peak'],
                    alpha=0.6, s=80, color='#9467bd')
    min_val = min(comparison_df['V4_Peak'].min(), comparison_df['IT_Peak'].min())
    max_val = max(comparison_df['V4_Peak'].max(), comparison_df['IT_Peak'].max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    axes[0].set_xlabel("Peak Recall in V4", fontsize=12)
    axes[0].set_ylabel("Peak Recall in IT", fontsize=12)
    axes[0].set_title("IT vs V4", fontsize=13, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_aspect('equal', adjustable='box')

    # --- Plot 2: IT vs Multimodal ---
    axes[1].scatter(comparison_df['MM_Peak'], comparison_df['IT_Peak'],
                    alpha=0.6, s=80, color='#e377c2')
    min_val = min(comparison_df['MM_Peak'].min(), comparison_df['IT_Peak'].min())
    max_val = max(comparison_df['MM_Peak'].max(), comparison_df['IT_Peak'].max())
    axes[1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    axes[1].set_xlabel("Peak Recall in Multimodal", fontsize=12)
    axes[1].set_ylabel("Peak Recall in IT", fontsize=12)
    axes[1].set_title("IT vs Multimodal", fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_aspect('equal', adjustable='box')

    # --- Plot 3: V4 vs Multimodal ---
    axes[2].scatter(comparison_df['MM_Peak'], comparison_df['V4_Peak'],
                    alpha=0.6, s=80, color='#7f7f7f')
    min_val = min(comparison_df['MM_Peak'].min(), comparison_df['V4_Peak'].min())
    max_val = max(comparison_df['MM_Peak'].max(), comparison_df['V4_Peak'].max())
    axes[2].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    axes[2].set_xlabel("Peak Recall in Multimodal", fontsize=12)
    axes[2].set_ylabel("Peak Recall in V4", fontsize=12)
    axes[2].set_title("V4 vs Multimodal", fontsize=13, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_aspect('equal', adjustable='box')

    plt.tight_layout()

    save_path = "/share/klab/danthes/rdaubert/GRU/results/model_performance/peak_category_comparison_IT_V4_joint_concatenated_scatter.png"
    plt.savefig(save_path)
    print(f"\n✅ Scatter plot saved to: {save_path}")
    plt.close()


# --- EXECUTION (PEAK) ---
results_it_path = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_IT/results.pkl"
results_v4_path = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_V4/results.pkl"
results_mm_path = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/multimodal/multimodal_50-350_loss_at_all_TS/results.pkl"


def load_and_compare_three(it_path, v4_path, mm_path):
    """Load and compare IT, V4, and Multimodal models."""

    # 1. Load Results
    try:
        with open(it_path, "rb") as f:
            results_it = pickle.load(f)
        with open(v4_path, "rb") as f:
            results_v4 = pickle.load(f)
        with open(mm_path, "rb") as f:
            results_mm = pickle.load(f)
    except FileNotFoundError as e:
        print(f"\nERROR: One of the files was not found: {e}")
        print("Please update the file paths before running.")
        return

    print("--- Analyzing IT ROI Results ---")
    cats_it, peaks_it = find_peak_category_accuracy(results_it, 'IT')
    print(f"IT analyzed for {len(cats_it)} categories.")

    print("\n--- Analyzing V4 ROI Results ---")
    cats_v4, peaks_v4 = find_peak_category_accuracy(results_v4, 'V4')
    print(f"V4 analyzed for {len(cats_v4)} categories.")

    print("\n--- Analyzing Multimodal Results ---")
    cats_mm, peaks_mm = find_peak_category_accuracy(results_mm, 'Multimodal')
    print(f"Multimodal analyzed for {len(cats_mm)} categories.")

    # 4. Plot Comparisons
    print("\n=== GENERATING PLOTS (PEAK) ===")
    plot_peak_category_comparison_three(peaks_it, peaks_v4, peaks_mm)
    plot_scatter_comparison_three(peaks_it, peaks_v4, peaks_mm)

    print("\n✅ All peak plots generated successfully!")


load_and_compare_three(results_it_path, results_v4_path, results_mm_path)




#-----------------------Mean


def find_mean_category_accuracy(results_dict, roi_name):
    """
    Calculates the mean recall achieved for each category across all timepoints.
    """
    if 'rdms' not in results_dict or 'categories' not in results_dict:
        print(f"Error: 'rdms' or 'categories' key missing in results for {roi_name}.")
        return [], None

    rdms = results_dict['rdms']
    mean_scores = np.mean(rdms, axis=0)
    category_names = results_dict['categories']

    return category_names, pd.Series(mean_scores, index=category_names)


def plot_mean_category_comparison_three(mean_it, mean_v4, mean_mm):
    """
    Bar chart comparing mean recall across IT, V4, and Multimodal.
    """
    if mean_it is None or mean_v4 is None or mean_mm is None:
        print("Cannot plot: One or more mean data structures are missing.")
        return

    comparison_df = pd.DataFrame({
        'IT_mean': mean_it,
        'V4_mean': mean_v4,
        'Multimodal_mean': mean_mm # <-- Column defined here
    }).dropna()

    if comparison_df.empty:
        print("🚨 ERROR: Comparison DataFrame is EMPTY after alignment. Cannot plot.")
        return

    print("\n--- DEBUG DATA CHECK (Bar Chart) ---")
    print(comparison_df.head())

    categories = comparison_df.index

    plt.figure(figsize=(20, 8))
    bar_width = 0.25
    index = np.arange(len(categories))

    plt.bar(index - bar_width, comparison_df['IT_mean'], bar_width,
            label='IT mean Recall', color='#004D99')
    plt.bar(index, comparison_df['V4_mean'], bar_width,
            label='V4 mean Recall', color='#FF8C00')
    plt.bar(index + bar_width, comparison_df['Multimodal_mean'], bar_width,
            label='V4_IT mean Recall', color='#228B22')

    plt.xlabel("Semantic Category", fontsize=14)
    plt.ylabel("Mean Recall Score", fontsize=14)
    plt.title("Mean Categorical Performance Comparison: IT vs V4 vs Joint V4_IT", fontsize=16, pad=20)
    plt.xticks(index, categories, rotation=60, ha="right")
    plt.legend(fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    save_path = "/share/klab/danthes/rdaubert/GRU/results/model_performance/mean_category_comparison_IT_V4_joint_concatenated.png"
    plt.savefig(save_path)
    print(f"\n✅ Bar plot saved to: {save_path}")
    plt.close()


def plot_mean_scatter_comparison_three(mean_it, mean_v4, mean_mm):
    """
    Creates three scatter plots: IT vs V4, IT vs MM, V4 vs MM.
    """
    if mean_it is None or mean_v4 is None or mean_mm is None:
        print("Cannot plot: One or more mean data structures are missing.")
        return

    comparison_df = pd.DataFrame({
        'IT_mean': mean_it,
        'V4_mean': mean_v4,
        'Multimodal_mean': mean_mm # <-- Column defined here
    }).dropna()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # --- Plot 1: IT vs V4 ---
    axes[0].scatter(comparison_df['V4_mean'], comparison_df['IT_mean'],
                    alpha=0.6, s=80, color='#9467bd')
    min_val = min(comparison_df['V4_mean'].min(), comparison_df['IT_mean'].min())
    max_val = max(comparison_df['V4_mean'].max(), comparison_df['IT_mean'].max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    axes[0].set_xlabel("Mean Recall in V4", fontsize=12)
    axes[0].set_ylabel("Mean Recall in IT", fontsize=12)
    axes[0].set_title("IT vs V4", fontsize=13, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_aspect('equal', adjustable='box')

    # --- Plot 2: IT vs Multimodal ---
    # FIX: Changed 'MM_mean' to 'Multimodal_mean'
    axes[1].scatter(comparison_df['Multimodal_mean'], comparison_df['IT_mean'],
                    alpha=0.6, s=80, color='#e377c2')
    min_val = min(comparison_df['Multimodal_mean'].min(), comparison_df['IT_mean'].min())
    max_val = max(comparison_df['Multimodal_mean'].max(), comparison_df['IT_mean'].max())
    axes[1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    axes[1].set_xlabel("Mean Recall in Multimodal", fontsize=12)
    axes[1].set_ylabel("Mean Recall in IT", fontsize=12)
    axes[1].set_title("IT vs Multimodal", fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_aspect('equal', adjustable='box')

    # --- Plot 3: V4 vs Multimodal ---
    # FIX: Changed 'MM_peak' to 'Multimodal_mean' (and checked the max call)
    axes[2].scatter(comparison_df['Multimodal_mean'], comparison_df['V4_mean'],
                    alpha=0.6, s=80, color='#7f7f7f')
    min_val = min(comparison_df['Multimodal_mean'].min(), comparison_df['V4_mean'].min())
    max_val = max(comparison_df['Multimodal_mean'].max(), comparison_df['V4_mean'].max())
    axes[2].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    axes[2].set_xlabel("Mean Recall in Multimodal", fontsize=12)
    axes[2].set_ylabel("Mean Recall in V4", fontsize=12)
    axes[2].set_title("V4 vs Multimodal", fontsize=13, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_aspect('equal', adjustable='box')

    plt.tight_layout()

    save_path = "/share/klab/danthes/rdaubert/GRU/results/model_performance/mean_category_comparison_IT_V4_joint_concatenated_scatter.png"
    plt.savefig(save_path)
    print(f"\n✅ Scatter plot saved to: {save_path}")
    plt.close()


# --- EXECUTION (MEAN) ---
results_it_path = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_IT/results.pkl"
results_v4_path = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_-50-350_loss_at_all_TS_V4/results.pkl"
results_mm_path = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/multimodal/multimodal_50-350_loss_at_all_TS/results.pkl"


def load_and_compare_three_mean(it_path, v4_path, mm_path):
    """Load and compare IT, V4, and Multimodal models."""

    # 1. Load Results
    try:
        with open(it_path, "rb") as f:
            results_it = pickle.load(f)
        with open(v4_path, "rb") as f:
            results_v4 = pickle.load(f)
        with open(mm_path, "rb") as f:
            results_mm = pickle.load(f)
    except FileNotFoundError as e:
        print(f"\nERROR: One of the files was not found: {e}")
        print("Please update the file paths before running.")
        return

    print("--- Analyzing IT ROI Results ---")
    # FIX: Assign the results to mean_it
    cats_it, mean_it = find_mean_category_accuracy(results_it, 'IT')
    print(f"IT analyzed for {len(cats_it)} categories.")

    print("\n--- Analyzing V4 ROI Results ---")
    # FIX: Assign the results to mean_v4
    cats_v4, mean_v4 = find_mean_category_accuracy(results_v4, 'V4')
    print(f"V4 analyzed for {len(cats_v4)} categories.")

    print("\n--- Analyzing Multimodal Results ---")
    # FIX: Assign the results to mean_mm
    cats_mm, mean_mm = find_mean_category_accuracy(results_mm, 'Multimodal')
    print(f"Multimodal analyzed for {len(cats_mm)} categories.")

    # 4. Plot Comparisons
    print("\n=== GENERATING PLOTS (MEAN) ===")
    # Pass the correctly defined variables
    plot_mean_category_comparison_three(mean_it, mean_v4, mean_mm)
    plot_mean_scatter_comparison_three(mean_it, mean_v4, mean_mm)

    print("\n✅ All mean plots generated successfully!")


load_and_compare_three_mean(results_it_path, results_v4_path, results_mm_path)