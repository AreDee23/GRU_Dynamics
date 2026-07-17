"""import pickle
import numpy as np



pkl_path = "/share/klab/danthes/rdaubert/GRU/results/rdms/default_GRU_hidden_fold0_rdms.pkl"

with open(pkl_path, "rb") as f:
    data = pickle.load(f)

print("RDMs shape:", data['rdms'].shape)
print("Times:", data['times'])
print("Times length:", len(data['times']))
print("\nAre times unique?", len(np.unique(data['times'])) == len(data['times']))
print("Unique times:", np.unique(data['times']))"""




'''"import pickle
with o
pen("/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/default_GRU_hidden_fold0_rdms.pkl", "rb") as f:
    res = pickle.load(f)
train_idx, test_idx = res["fold_splits"][0]
print(f"Training trials: {len(train_idx)}")
print(f"Test trials: {len(test_idx)}")
'''''


import pickle
with open("/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/default/monkeyF-labels_category-sessions_0_1_2_3_4_5-rois_3-arrays_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_16-baseline_0-standardize_1-lfp-temporal_diff_False-shuffle_time_False-avg_input_False-avg_input_n_steps_None-config_rnn_decoder_config-fold_0.pt", "rb") as f:
    res = pickle.load(f)

print(res["data_cfg"])