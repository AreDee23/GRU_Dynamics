import pickle
import numpy as np

filepath = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_bigT_IT/time_resolved_confusion_matrices.pkl"

with open(filepath, 'rb') as f:
    data = pickle.load(f)

if "confusion_matrices" in data:
    confusions = data["confusion_matrices"]
    print(f"Raw confusion_matrices shape: {confusions.shape}")
    print(f"Sum: {confusions.sum()}")
    print(f"All zeros? {np.all(confusions == 0)}")
    print(f"Min: {confusions.min()}, Max: {confusions.max()}")

    # Check first timepoint, first fold
    print(f"\nFirst fold, first timepoint:")
    print(confusions[0, 0, :5, :5])
    print(f"Row sums: {confusions[0, 0].sum(axis=1)[:5]}")
elif "rdms" in data:
    print("Already converted to 'rdms' format")
    rdms = data["rdms"]
    print(f"RDM shape: {rdms.shape}")
    print(f"Sum: {rdms.sum()}")