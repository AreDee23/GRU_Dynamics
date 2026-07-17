
import pickle as pkl
import glob
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/default"

files = glob.glob(f"{RESULTS_DIR}/*.pkl")
print(f"found {len(files)} result file(s)")

with open(files[0], "rb") as f:
    res = pkl.load(f)

accs  = res["accuracies_per_fold"]
times = res["times"]
print(f"mean acc: {accs.mean():.3f} ± {accs.std():.3f}")
print(f"decoding times: {times}")



n_classes = len(np.unique(res["data_cfg"]["labels"]))# or load from res["data_cfg"]
chance = 1 / n_classes

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(range(len(accs)), accs, color="steelblue", alpha=0.8)
ax.axhline(accs.mean(), color="k", lw=1.2, ls="--",
           label=f"mean = {accs.mean():.3f}")
ax.axhline(chance, color="gray", lw=1, ls=":",
           label=f"chance = {chance:.3f}")
ax.set_xticks(range(len(accs)))
ax.set_xticklabels([f"fold {i+1}" for i in range(len(accs))])
ax.set_ylabel("accuracy")
ax.legend()
ax.set_title("GRU decoding accuracy per fold")
plt.tight_layout()
plt.savefig("/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/default/png/fold_accuracies.png", dpi=150)
plt.show()


print(res["data_cfg"])