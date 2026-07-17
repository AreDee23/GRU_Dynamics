import h5py
import numpy as np

H5 = "/share/klab/danthes/rdaubert/GRU/datasets/monkeyF/allMUA.h5"

with h5py.File(H5, "r") as f:
    array_ids = f["array_ids"][:]  # [1024]
    rois      = f["rois"][:]       # [1024]

print("unique arrays:", np.unique(array_ids))
print("unique ROIs:",   np.unique(rois))

# how many channels per array
for a in np.unique(array_ids):
    print(f"  array {a}: {(array_ids == a).sum()} channels")

# how many channels per ROI
for r in np.unique(rois):
    print(f"  ROI {r}: {(rois == r).sum()} channels")
