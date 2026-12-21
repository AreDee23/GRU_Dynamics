import pickle
import numpy as np

filepath = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_bigT_IT/time_resolved_confusion_matrices.pkl"

with open(filepath, 'rb') as f:
    data = pickle.load(f)

rdms = data['rdms']

print(f"RDM shape: {rdms.shape}")
print(f"RDM min: {rdms.min()}, max: {rdms.max()}, mean: {rdms.mean()}")
print(f"RDM sum: {rdms.sum()}")
print(f"All zeros? {np.all(rdms == 0)}")

# Check a specific timepoint
print(f"\nFirst timepoint, first class row:")
print(rdms[0, 0, :10])