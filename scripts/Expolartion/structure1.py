import pickle as pkl
import os
from os import path

ROOT = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding"
roi_dir = "monkeyF_rnn_lfp_bigT_IT"
roi_path = path.join(ROOT, roi_dir)

# Find first pkl file
pkl_files = [f for f in os.listdir(roi_path) if f.endswith('.pkl')]
print(f"Found pkl files: {pkl_files[:3]}")

if pkl_files:
    filepath = path.join(roi_path, pkl_files[0])
    print(f"\nLoading: {filepath}")

    with open(filepath, 'rb') as f:
        results = pkl.load(f)

    print(f"\nType: {type(results)}")
    print(f"\nKeys: {list(results.keys()) if isinstance(results, dict) else 'Not a dict'}")

    if isinstance(results, dict):
        for key in results.keys():
            val = results[key]
            print(f"  {key}: {type(val).__name__}", end="")
            if isinstance(val, (list, tuple)):
                print(f" (len={len(val)})", end="")
                if len(val) > 0:
                    print(f", first item type: {type(val[0]).__name__}", end="")
            elif isinstance(val, dict):
                print(f" (keys: {list(val.keys())[:5]})", end="")
            print()

print(results["accuracies_per_fold"].shape)

print(type(results["accuracies_per_fold"]))
print(results["accuracies_per_fold"].dtype)
print(len(results["accuracies_per_fold"]))

for i, x in enumerate(results["accuracies_per_fold"]):
    print(f"\nFold {i}")
    print("type:", type(x))

    if hasattr(x, "shape"):
        print("shape:", x.shape)

    if isinstance(x, dict):
        print("keys:", x.keys())

    elif isinstance(x, (list, tuple)):
        print("length:", len(x))
        if len(x):
            print("first element type:", type(x[0]))
            if hasattr(x[0], "shape"):
                print("first element shape:", x[0].shape)