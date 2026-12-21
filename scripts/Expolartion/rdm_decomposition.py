import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pickle
import argparse
from scipy.optimize import nnls
from scipy.stats import ttest_rel, wilcoxon
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")



RESULTS_DIR = "/share/klab/danthes/rdaubert/GRU/results/rdms"
META_CSV    = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"
SAVEDIR     = "/share/klab/danthes/rdaubert/GRU/results/rdm_decomposition"

#Loading rdm .pkls

# inspect_pickle.py
import pickle
import sys
import numpy as np

pkl_paths = {
  #  "V1_restandardized": f"{RESULTS_DIR}/V1_rdms_restandardized_1.pkl",
   # "V4_restandardized": f"{RESULTS_DIR}/V4_rdms_restandardized_1.pkl",
   # "IT_restandardized": f"{RESULTS_DIR}/IT_rdms_restandardized_1.pkl",
   # "GRU_hidden_fold0": f"{RESULTS_DIR}/default_GRU_hidden_fold0_rdms.pkl",
   # "GRU_hidden_avg_IT": f"{RESULTS_DIR}/monkeyF_rnn_lfp_bigT_IT_GRU_averaged_rdms.pkl",
    #"GRU_hidden_avg_V4": f"{RESULTS_DIR}/monkeyF_rnn_lfp_bigT_V4_GRU_averaged_rdms.pkl",
    #"GRU_hidden_avg_V1": f"{RESULTS_DIR}/monkeyF_rnn_lfp_bigT_V1_GRU_averaged_rdms.pkl"
    "GRU_hidden_loss_at_all_T_V1": f"{RESULTS_DIR}/monkeyF_rnn_lfp_bigT_V1_loss_at_all_T_GRU_averaged_rdms.pkl",
    "GRU_hidden_loss_at_all_T_V4": f"{RESULTS_DIR}/monkeyF_rnn_lfp_bigT_V4_loss_at_all_T_GRU_averaged_rdms.pkl",
    "GRU_hidden_loss_at_all_T_IT": f"{RESULTS_DIR}/monkeyF_rnn_lfp_bigT_IT_loss_at_all_T_GRU_averaged_rdms.pkl"

}
#pkl_path =  "GRU_hidden_loss_at_all_T_IT": f"{RESULTS_DIR}/monkeyF_rnn_lfp_bigT_IT_loss_at_all_T_GRU_averaged_rdms.pkl"


def load_pickle(pkl_path):
    """
    Load RDM data from a pickle file.

    Args:
        pkl_path (str or Path): Path to the pickle file

    Returns:
        dict: Contains keys 'rdms', 'times', 'categories'

    Raises:
        FileNotFoundError: If pickle file doesn't exist
        KeyError: If required keys missing
        ValueError: If array shapes don't match
    """

    # Step 1: Convert to Path object
    pkl_path = Path(pkl_path)

    # Step 2: Check file exists
    if not pkl_path.exists():
        raise FileNotFoundError(f"Pickle file not found: {pkl_path}")

    # Step 3: Load pickle
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
    except Exception as e:
        raise ValueError(f"Failed to load pickle {pkl_path}: {e}")

    # Step 4: Check required keys exist
    required_keys = ['rdms', 'times', 'categories']
    for key in required_keys:
        if key not in data:
            raise KeyError(f"Missing key '{key}' in pickle {pkl_path}")

    # Step 5: Validate shapes match
    n_times = data['rdms'].shape[0]
    n_stim = data['rdms'].shape[1]
    n_stim_2 = data['rdms'].shape[2]

    # Check: rdms should be square in last two dims
    if n_stim != n_stim_2:
        raise ValueError(f"RDM not square: {n_stim} vs {n_stim_2}")

    # Check: times length matches
    if len(data['times']) != n_times:
        raise ValueError(f"Times mismatch: rdms has {n_times}, times has {len(data['times'])}")

    # Check: categories length matches
    if len(data['categories']) != n_stim:
        raise ValueError(f"Categories mismatch: rdms has {n_stim}, categories has {len(data['categories'])}")

    # Step 6: Print info
    print(f"✓ Loaded: {pkl_path.name}")
    print(f"  RDM shape: {data['rdms'].shape}")
    print(f"  Times: {data['times'][0]:.0f} to {data['times'][-1]:.0f} ms")
    print(f"  Stimuli: {n_stim}")

    # Step 7: Return data
    return {
        'rdms': data['rdms'],
        'times': data['times'],
        'categories': data['categories']
    }

'''
# Test with one file
test_data = load_pickle(
    "/share/klab/danthes/rdaubert/GRU/results/rdms/monkeyF_rnn_lfp_bigT_IT_loss_at_all_T_GRU_averaged_rdms.pkl"
)

# Verify it returned the right thing
print(f"\nReturned keys: {test_data.keys()}")
print(f"RDM shape: {test_data['rdms'].shape}")
'''


def load_all_rdm_data(brain_paths, gru_paths, meta_csv):
    """
    Load all RDM data (brain + GRU for all ROIs) and metadata.

    Args:
        brain_paths (dict): {'V1': path, 'V4': path, 'IT': path}
        gru_paths (dict): {'V1': path, 'V4': path, 'IT': path}
        meta_csv (str): Path to stimulus metadata CSV

    Returns:
        dict: Contains 'brain', 'gru', 'metadata'
    """
