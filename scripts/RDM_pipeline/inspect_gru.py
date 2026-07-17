"""
inspect_gru_model.py
--------------------
Inspect the saved GRU model (.pt file) to understand:
- The model architecture
- What hooks we can attach to extract hidden states
- Input/output dimensions at each layer

Run this first before writing the extraction pipeline.
"""

import torch
import glob
import os

RESULTS_DIR = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding"

# find all saved model files
pt_files = glob.glob(f"{RESULTS_DIR}/**/*.pt", recursive=True)
print(f"Found {len(pt_files)} .pt files:")
for f in pt_files:
    print(f"  {f}")

if len(pt_files) == 0:
    print("No .pt files found — check RESULTS_DIR path")
    exit()

# load the first fold of the first run
pt_files_fold0 = [f for f in pt_files if "fold_0" in f]
if len(pt_files_fold0) == 0:
    pt_files_fold0 = pt_files[:1]

model_path = pt_files_fold0[0]
print(f"\nLoading: {model_path}")

model = torch.load(model_path, map_location="cpu", weights_only=False)
print(f"\nModel type: {type(model)}")
print(f"\nModel architecture:")
print(model)

print(f"\nModel named modules:")
for name, module in model.named_modules():
    print(f"  {name:40s} {type(module).__name__}")

print(f"\nModel state dict keys:")
for k, v in model.state_dict().items():
    print(f"  {k:50s} {v.shape}")