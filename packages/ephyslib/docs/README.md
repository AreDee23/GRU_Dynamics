# ephyslib Documentation

(WARNING: This documentation was automatically generated)

This package provides a set of utility functions and classes for electrophysiology data analysis. Below is a brief overview of the available modules and their main functions.

---

## Module Index

### `connectivity.py`

- **select_data_for_inter_area_fit**: Prepares data for inter-area model fitting.
- **fit_inter_area_model**: Fits regression models between two brain areas.
- **fit_inter_area_models_over_time**: Fits models across multiple time points and delays.
- **load_memmap_from_filename**: Loads memory-mapped numpy arrays with shape/dtype inferred from filename.

### `crossvalidation.py`

- **ImageStratifiedShuffleSplit**: Custom cross-validator for stratified image-based splits.

### `interactive_utils.py`

- **show_struct**: Recursively prints the structure and shapes of nested dictionaries and arrays.

### `plotting.py`

- **scatter_with_images**: Scatter plot with images as points.
- **load_and_crop_image**: Loads and optionally crops images to a circular mask.
- **plot_rdm_with_imlabels**: Plots RDMs with image labels.

### `preprocessing.py`

- **mean_center_per_sess**: Mean-centers data per session.
- **zscore_per_sess**: Z-scores data per session.
- **global_scaling**: Globally scales data across trials and channels.

### `rdi.py`

- **compute_rdi_estimates**: Computes representational dissimilarity index (RDI) estimates for a stimulus.

### `rdm.py`

- **compute_robust_rdm**: Computes robust RDMs by averaging over multiple samples.

### `reliability.py`

- **response_reliability**: Computes reliability of responses for a single stimulus.
- **response_reliability_for_stimuli**: Computes reliabilities for a set of stimuli.
- **response_reliability_for_stimulus_and_time**: Computes reliabilities over time for each stimulus.

### `stimulus_response.py`

- **compute_stimulus_responses**: Computes average responses for each stimulus.

---

For more details, refer to the docstrings in each module.
