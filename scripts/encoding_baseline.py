import gc
import os
from typing import Sequence

import numpy as np
import pickle

from encoding import (
    get_trial_embeddings,
    load_embeddings,
    load_neural_data,
    plot_channel_histograms,
    plot_layer_performance,
    plot_pca_cumulative_variance,
    run_ridge_encoding,
    select_time_window,
)

# -------------------------
# Global config
# -------------------------
MONKEY = "monkeyF"
MODEL = "resnet18"

T_MIN = 70
T_MAX = 90

N_SPLITS = 5
ALPHA = 1.0
PCA_VAR = 0.95

SESSION_IDS = np.array([0, 1, 2, 3, 4, 5])

LAYER_NAMES = [
    "conv1",
    "layer1.0.conv1",
    "layer2.0.conv1",
    "layer3.0.conv1",
    "layer4.0.conv1",
    "fc",
]

RUN_PCA_DIAG = False  # whether to run PCA diagnostic plots
PCA_DIAG_MAX_COMPONENTS = 512     # cap for PCA knee plot analysis

# -------------------------
# Paths
# -------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
RESULTS_ROOT = os.path.join(REPO_ROOT, "results", "encoding", "baseline")


def _make_prefix(
    *,
    monkey: str,
    roi_name: str,
    array_indices: np.ndarray,
    t_min: int,
    t_max: int,
    model: str,
    pca_var: float,
) -> str:
    array_tag = f"array{int(array_indices.min())}-{int(array_indices.max())}"
    #return f"{monkey}_{roi_name}_{array_tag}_{t_min}-{t_max}ms_{model}_pca{int(pca_var*100)}"
    return f"{roi_name}_{array_tag}_{t_min}-{t_max}ms_pca{pca_var:.2f}"


def run_baseline_encoding(
    *,
    embedding_data,  # EmbeddingData
    roi_name: str,
    roi_code: np.ndarray,
    array_indices: np.ndarray,
    layer_names: Sequence[str] = LAYER_NAMES,
) -> list:
    
    roi_root = os.path.join(RESULTS_ROOT, roi_name.lower())
    layer_summary_dir = os.path.join(roi_root, "layer_summary")
    channel_hist_dir = os.path.join(roi_root, "channel_histograms")
    pca_diag_dir = os.path.join(roi_root, "pca_diagnostics")
    raw_dir = os.path.join(roi_root, "raw")

    for d in (layer_summary_dir, channel_hist_dir, pca_diag_dir, raw_dir):
        os.makedirs(d, exist_ok=True)



    prefix_base = _make_prefix(
        monkey=MONKEY,
        roi_name=roi_name,
        array_indices=array_indices,
        t_min=T_MIN,
        t_max=T_MAX,
        model=MODEL,
        pca_var=PCA_VAR,
    )

    data_cfg = dict(
        monkey=MONKEY,
        labels="category",
        baseline=0,
        session_ids=SESSION_IDS,
        array_indices=array_indices,
        rois=roi_code,
        good_channel_threshold=-1,
        session_ids_for_channel_selection=SESSION_IDS,
        neural_data="lfp",
        dataset="allMUA",
    )

    neural = load_neural_data(data_cfg)
    X_window, _ = select_time_window(neural, t_min=T_MIN, t_max=T_MAX, average=True, zscore=True)
    X_window = X_window.astype(np.float32, copy=False)

    n_trials, n_channels = X_window.shape
    print(
        f"[{roi_name}] n_trials={n_trials}  n_channels={n_channels}  "
        f"time={T_MIN}-{T_MAX}ms  arrays={int(array_indices.min())}-{int(array_indices.max())}"
    )

    results_per_layer = []
    for layer in layer_names:
        E_trials = get_trial_embeddings(
            embedding_data,
            layer=layer,
            im_number=neural.im_number,
            pooling="gap",
        ).astype(np.float32, copy=False)

        res = run_ridge_encoding(
            E=E_trials,
            N=X_window,
            im_number=neural.im_number,
            n_splits=N_SPLITS,
            alpha=ALPHA,
            pca_var=PCA_VAR,
            config=dict(
                monkey=MONKEY,
                roi=roi_name,
                array_indices=array_indices,
                model=MODEL,
                layer=layer,
                t_min=T_MIN,
                t_max=T_MAX,
            ),
        )
        results_per_layer.append(res)

        raw_fname = f"{prefix_base}_{layer}_encoding_results.pkl"
        with open(os.path.join(raw_dir, raw_fname), "wb") as f:
            pickle.dump(res, f)


        print(
            f"Layer={layer:15s} mean_r={float(np.nanmean(res.scores_corr)):.3f} "
            f"mean_r2={float(np.nanmean(res.scores_r2)):.3f}"
        )
        print(f"  PCA comps per fold: {res.n_components_per_fold}")
        print(f"  Explained var kept per fold: {[round(v, 4) for v in res.explained_var_per_fold]}")

        plot_channel_histograms(res, savedir=channel_hist_dir, prefix=f"{prefix_base}_{layer}")

        if RUN_PCA_DIAG:
            plot_pca_cumulative_variance(
                E_trials,
                max_components=PCA_DIAG_MAX_COMPONENTS,
                target_var=PCA_VAR,
                savedir=pca_diag_dir,
                prefix=f"{prefix_base}_{layer}",
            )

        del E_trials
        gc.collect()

    plot_layer_performance(list(layer_names), results_per_layer, savedir=layer_summary_dir, metric="corr", prefix=prefix_base)
    plot_layer_performance(list(layer_names), results_per_layer, savedir=layer_summary_dir, metric="r2", prefix=prefix_base)

    del neural, X_window
    gc.collect()

    return results_per_layer


if __name__ == "__main__":
    # Load once
    embedding_data = load_embeddings(MODEL)

    run_baseline_encoding(
        embedding_data=embedding_data,
        roi_name="IT",
        roi_code=np.array([3]),
        array_indices=np.arange(16) + 1,
    )
    
    run_baseline_encoding(
        embedding_data=embedding_data,
        roi_name="V4",
        roi_code=np.array([2]),
        array_indices=np.arange(16) + 1,
    )
    
    run_baseline_encoding(
        embedding_data=embedding_data,
        roi_name="V1",
        roi_code=np.array([1]),
        array_indices=np.arange(16) + 1,
    )
