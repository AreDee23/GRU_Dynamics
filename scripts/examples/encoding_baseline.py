import numpy as np

from encoding import (
    load_neural_data,
    select_time_window,
    load_embeddings,
    get_trial_embeddings,
    run_ridge_encoding,
)

# 1) Neural data config
data_cfg = dict(
    monkey="monkeyF",
    labels="category",
    baseline=0,
    session_ids=np.array([0, 1, 2, 3, 4, 5]),
    array_indices=[11],
    rois=np.array([3]),  # IT
    good_channel_threshold=-1,
    session_ids_for_channel_selection=np.array([0, 1, 2, 3, 4, 5]),
    neural_data="lfp",
    dataset="allMUA",
)

neural = load_neural_data(data_cfg)
X_window, _ = select_time_window(neural, t_min=110, t_max=130, average=True, zscore=True)

# 2) Embeddings
embedding_data = load_embeddings("resnet18")
E_trials = get_trial_embeddings(embedding_data, layer="layer4.0.conv1", im_number=neural.im_number)

# 3) Encoding
results = run_ridge_encoding(
    E=E_trials,
    N=X_window,
    im_number=neural.im_number,
    n_splits=5,
    alpha=1.0,
    pca_var=0.95,
    config=dict(
        monkey="monkeyF",
        roi="IT",
        array_indices=[11],
        model="resnet18",
        layer="layer4.0.conv1",
        t_min=110,
        t_max=130,
    ),
)

print("Mean channel r:", np.nanmean(results.scores_corr))
print("Mean channel R²:", np.nanmean(results.scores_r2))
print("PCA components per fold:", results.n_components_per_fold)
