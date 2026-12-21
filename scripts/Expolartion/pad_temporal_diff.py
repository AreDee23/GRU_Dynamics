import pickle
import numpy as np
import os

# Path to the temporal_diff results file
results_path = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/monkeyF_rnn_lfp_temporal_diff_-50-350_loss_at_all_TS_IT/results.pkl"

print(f"Loading: {results_path}")
with open(results_path, 'rb') as f:
    r = pickle.load(f)

times = r['times']
accs = r['balanced_accuracy']

print(f"Before: times shape={len(times)}, accs shape={len(accs)}")

# Pad times if needed
if len(times) != len(accs):
    print(f"Shape mismatch! Padding times...")

    if len(times) == len(accs) - 1:
        # Need to add one point at the beginning
        dt = times[1] - times[0]  # Get time step (should be 10ms)
        first_time = times[0] - dt
        times = np.concatenate([[first_time], times])
        r['times'] = times
        print(f"✓ Padded: added {first_time}ms at the beginning")

print(f"After: times shape={len(times)}, accs shape={len(accs)}")

# Save back
print(f"Saving back to: {results_path}")
with open(results_path, 'wb') as f:
    pickle.dump(r, f)

print("✓ Done!")
