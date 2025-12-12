
import numpy as np

from encoding import (
    load_neural_data,
    select_time_window,
    load_embeddings,
    get_trial_embeddings,
    run_ridge_encoding,
    plot_layer_performance,
)



# 1) Neural data config
data_cfg = dict(
    monkey="monkeyF",
    labels="category",
    baseline=0,
    session_ids=np.array([0, 1, 2, 3, 4, 5]),
    array_indices=np.arange(4) + 1,
    rois=np.array([1]),  # V1
    good_channel_threshold=-1,
    session_ids_for_channel_selection=np.array([0, 1, 2, 3, 4, 5]),
    neural_data="lfp",
    dataset="allMUA",
)

neural = load_neural_data(data_cfg)
X_window, _ = select_time_window(neural, t_min=110, t_max=130, average=True, zscore=True)

# 2) Embeddings
embedding_data = load_embeddings("resnet18")

# pick a subset or use all selected layers
layer_names = [
    "conv1",
    "layer1.0.conv1",
    "layer2.0.conv1",
    "layer3.0.conv1",
    "layer4.0.conv1",
    "fc",
]
results_per_layer = []

for layer in layer_names:
    E_trials = get_trial_embeddings(
        embedding_data,
        layer=layer,
        im_number=neural.im_number,
        pooling="gap",
    )

    res = run_ridge_encoding(
        E=E_trials, # trial-wise embeddings
        N=X_window, # time-window-averaged neural data
        im_number=neural.im_number, # stimulus IDs
        n_splits=5,
        alpha=1.0,
        pca_var=0.99,
        config=dict(
            monkey="monkeyF",
            roi="V1",
            array_indices=np.arange(4) + 1,
            model="resnet18",
            layer=layer,
            t_min=110,
            t_max=130,
        ),
    )
    results_per_layer.append(res)
    print(f"Completed encoding for layer: {layer}")
    
plot_layer_performance(
    layer_names,
    results_per_layer,
    savedir="results/examples/encoding_baseline",
    metric="corr",
    prefix="monkeyF_V1_array1-4_110-130ms_resnet18",
)
print("plots saved to results/examples/encoding_baseline")