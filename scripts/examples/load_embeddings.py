import os
from os import path
import pickle as pkl
import pandas as pd
import numpy as np
from macaquethings.data_util import load_data

# --------- choose embeddings
embedding_folder = './datasets/embeddings'
model = 'resnet18'


# --------- LOAD

embedding_path = path.join(embedding_folder, model, f"embeddings-{model}.pkl")

with open(embedding_path, 'rb') as f:
    embedding_data = pkl.load(f)

print('loaded embeddings for:', model)
print('availale layers:')
for layer in embedding_data['selected_nodes']:
    embedding = embedding_data['embeddings'][layer]
    print(f"    {layer.ljust(15)} - {embedding.shape}")


# embeddings are sorted alphabetically (corresponds to axis 0 in embedding arrays)
stim_names = embedding_data['stimulus_names']

# stim information
stim_info = pd.read_csv('./datasets/stimulus_information.csv')

# above, stim_info and the stimulus information table are sorted in the same way
# the column im_id contains the stim_id that is loaded when using the load_data function (see also rdm example)

# -- example matching neural data for one array in IT to embeddings:

data_cfg = dict(
    monkey="monkeyF",  # which monkey to load. Can be monkeyF or monkeyN
    labels="category", # labels to use. Can be any column in stimulus_information.csv. Most commonly 'filenames' or 'category'
    baseline=0,        # whether to apply baseline correction. Usually not necessary
    session_ids=np.array([0, 1, 2, 3, 4, 5]),  # which sessions to include. For monkeyF available sessions are [0, 1, 2, 3, 4, 5]. For monkeyN [0, 3, 4]
    array_indices=[11],                         # which arrays to use. Both monkeys have 16 arrays, 6 is reported broken for monkeyN
    rois=np.array([3]),                        # which rois to load. Can be 1 (V1), 2 (V4) and 3 (IT), or any combination
    good_channel_threshold=1.5,                # filter channels based on dprime. Negative numbers imply no filtering.
    session_ids_for_channel_selection=np.array([0, 1, 2, 3, 4, 5]),  # sessions to use for dprime. Usually same as session_ids
    neural_data="lfp",                         # lfp or mua, usually lfp.
    dataset="allMUA",                          # allows loading of other datasets such as the original THINGS 22k dataset.
)

time, X, y, groups, im_number, sess_idx, info, (roi_str, arr_str, sess_str), data = load_data.load_data(data_cfg)


# since the stimuli for embeddings and in stim_info are sorted alphabetically we can directly use the im_number variable to get the embeddings for each trial
# ---------
# IMPORTANT
# ---------
# stimulus ids start counting at 1 (by matlab convention)
# so we need to correct for this:

layer = 'layer4.0.conv1'  # pick a layer
embeddings_select = embedding_data['embeddings'][layer]
embeddings_per_trial = embeddings_select[im_number - 1]  # -1 to convert to 0-based index for python

print(f'neural data: {X.shape}')
print(f'embeddings: {embeddings_per_trial.shape} (layer: {layer})')
