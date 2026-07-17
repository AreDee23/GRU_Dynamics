import h5py
import numpy as np
import pandas as pd

H5       = "/share/klab/danthes/rdaubert/GRU/datasets/monkeyF/allMUA.h5"
META_CSV = "/share/klab/danthes/rdaubert/GRU/datasets/stimulus_information.csv"

print("=" * 60)
print("1. H5 FILE STRUCTURE")
print("=" * 60)
with h5py.File(H5, "r") as f:
    for name, obj in f.items():
        print(f"  {name:20s} shape={obj.shape}  dtype={obj.dtype}")

print()
print("=" * 60)
print("2. TIME AXIS")
print("=" * 60)
with h5py.File(H5, "r") as f:
    time = f["time"][:]
print(f"  n timepoints : {len(time)}")
print(f"  range        : {time[0]:.0f} to {time[-1]:.0f} ms")
print(f"  step         : {np.diff(time).mean():.1f} ms")

print()
print("=" * 60)
print("3. SESSIONS")
print("=" * 60)
with h5py.File(H5, "r") as f:
    sess_idx  = f["sess_idx"][:]
    im_number = f["im_number"][:]
for s in np.unique(sess_idx):
    mask = sess_idx == s
    print(f"  session {s}: {mask.sum():5d} trials, "
          f"{len(np.unique(im_number[mask]))} unique images")

print()
print("=" * 60)
print("4. CHANNELS — ROIs AND ARRAYS")
print("=" * 60)
with h5py.File(H5, "r") as f:
    rois      = f["rois"][:]
    array_ids = f["array_ids"][:]

print(f"  total channels : {len(rois)}")
print()
for r in np.unique(rois):
    mask = rois == r
    arrays_in_roi = np.unique(array_ids[mask])
    print(f"  ROI {r}: {mask.sum():4d} channels  "
          f"arrays: {arrays_in_roi}")

print()
print("=" * 60)
print("5. IMAGES AND CATEGORIES")
print("=" * 60)
meta = pd.read_csv(META_CSV)
print(f"  CSV columns    : {meta.columns.tolist()}")
print(f"  total images   : {len(meta)}")
print(f"  total categories: {meta['category'].nunique()}")
print(f"  images per category:")
counts = meta.groupby('category').size()
print(f"    min={counts.min()}, max={counts.max()}, mean={counts.mean():.1f}")
print()
print("  first 10 categories:")
for cat in meta['category'].unique()[:10]:
    print(f"    {cat}")

print()
print("=" * 60)
print("6. TRIALS PER IMAGE")
print("=" * 60)
with h5py.File(H5, "r") as f:
    im_number = f["im_number"][:]
_, counts = np.unique(im_number, return_counts=True)
print(f"  trials per image: min={counts.min()}, "
      f"max={counts.max()}, mean={counts.mean():.1f}")