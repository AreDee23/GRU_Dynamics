" Run After computing RDM of each fold to get average RDM of the model"


import glob
import pickle as pkl
import numpy as np
import os

RUN_NAME = "monkeyF_rnn_lfp_bigT_V1_loss_at_all_T"
SAVEDIR = "/share/klab/danthes/rdaubert/GRU/results/rdms"
OUTPUT_FILE = os.path.join(SAVEDIR, f"{RUN_NAME}_GRU_averaged_rdms.pkl")

# Find all fold files for this spcific run
fold_files = glob.glob(os.path.join(SAVEDIR, f"{RUN_NAME}_GRU_hidden_fold*_rdms.pkl"))
print(f"Found {len(fold_files)} fold files.")

all_means = []
meta = None

for f_path in fold_files:
    with open(f_path, "rb") as f:
        data = pkl.load(f)
        # New line
        all_means.append(data["rdms"])
        if meta is None:
            # New line (match the "times" key from your save script)
            meta = {"categories": data["categories"], "decoding_times": data["times"]}

# Average across the fold dimension
# all_means shape: [folds, timesteps, cats, cats]
averaged_rdm = np.mean(all_means, axis=0)


final_results = {
    "rdms": averaged_rdm,
    "categories": meta["categories"],
    "times": meta["decoding_times"],
    "n_folds": len(fold_files)
}

with open(OUTPUT_FILE, "wb") as f:
    pkl.dump(final_results, f)

print(f"Successfully averaged {len(fold_files)} folds into {OUTPUT_FILE}")
