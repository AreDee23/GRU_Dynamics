import argparse
import os
import pickle as pkl
import subprocess
import sys
from os import path
from pprint import pprint

import numpy as np
import torch
import yaml
from ephyslib import crossvalidation
from ephyslib.decoding.rnn import GRU_Decoder
from ephyslib.decoding.torch_util import LabelEncoder, TrialDataset
from ephyslib.interactive_utils import show_struct
from macaquethings.data_util.load_data import cli_data_parser, load_data
from macaquethings.data_util.process_data import process_data
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import pickle

import wandb


def _git_hash(repo_dir):
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo_dir, stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def zscore_over_time(X, stats=None):
    """Z-score [trials, time, channels] data over (trials, time) axes per channel.
    Returns z-scored X and (mean, std) stats. Pass stats to apply train stats to test set.
    """
    if stats is None:
        mean = X.mean(axis=(0, 1), keepdims=True)
        std = X.std(axis=(0, 1), keepdims=True)
        stats = (mean, std)
    mean, std = stats
    return (X - mean) / (std + 1e-8), stats


_SCRIPT_DIR = path.dirname(path.abspath(__file__))
_EPHYSLIB_DIR = path.join(_SCRIPT_DIR, "..", "packages", "ephyslib")
git_hashes = {
    "amsdrift": _git_hash(_SCRIPT_DIR),
    "ephyslib": _git_hash(_EPHYSLIB_DIR),
}
print("git hashes:", git_hashes)



# ------------------------------ ARGS FOR DECODING


parser = argparse.ArgumentParser()
parser.add_argument(
    "--run-name",
    type=str,
    default="default",
    help="subfolder for run. Will not overwrite results with same name.",
)
parser.add_argument(
    "--rnn-config",
    type=str,
    default="./config/rnn_decoder_config.yaml",
    help="path to yaml file specifying rnn decoder configuration.",
)

parser.add_argument(
    "--decode-time-first",
    type=int,
    default=50,
    help="first time (in ms) to decode from",
)
parser.add_argument(
    "--decode-time-last", type=int, default=250, help="last time (in ms) to decode from"
)
parser.add_argument(
    "--decode-time-step", type=int, default=10, help="stride between bins (in ms)"
)
parser.add_argument(
    "--temporal-diff",
    action="store_true",
    default=False,
    help="compute temporal differences before passing to RNN (incompatible with standardize_data)",
)
parser.add_argument(
    "--shuffle-time",
    action="store_true",
    default=False,
    help="shuffle time axis of each training trial on every access (val/test never shuffled)",
)
parser.add_argument(
    "--avg-input",
    action="store_true",
    default=False,
    help="average neural data over the decode time interval and repeat for --avg-input-n-steps timesteps (control: no dynamics, matched compute)",
)
parser.add_argument(
    "--avg-input-n-steps",
    type=int,
    default=None,
    help="number of timesteps to repeat the averaged input for (required when --avg-input is set)",
)
parser.add_argument(
    "--wandb-name",
    type=str,
    default=None,
    help="custom wandb run name (if None, auto-generated from run params)",
)

parser.add_argument(
    "--avg-time", type= int, default=None)


parser.add_argument(
    "--avg-input-phases",
    type=int,
    default=None,
    help="Split the decode window into this many equal phases and average within "
         "each phase (using ALL raw timepoints in the window, not the strided "
         "--decode-time-step subsample). Produces a sequence of length "
         "avg_input_phases with coarse-grained dynamics only. Mutually exclusive "
         "with --avg-input. avg_input_phases=1 = fully static (no dynamics), "
         "larger values approach full resolution.",
)

parser.add_argument(
    "--shuffle-phase-order",
    action="store_true",
    default=False,
    help="Only used with --avg-input-phases. Randomly permutes the order of the "
         "phase-averaged timesteps independently per trial, before feeding to the "
         "GRU. Preserves sequence length and per-timestep content, destroys real "
         "temporal order. Used as a control: compare accuracy here against the "
         "same --avg-input-phases value without this flag to isolate genuine "
         "dynamics/order effects from sequence-length/compute effects.",
)

args, _ = parser.parse_known_args()

data_cfg = dict(
    monkey="monkeyF",
    labels="category",
    baseline=0,
    session_ids=np.array(
        [
            0,
            1,
            2,
            3,
            4,
            5,
        ]
    ),
    array_indices=np.arange(16) + 1,
    rois=np.array([3]),
    good_channel_threshold=1.5,
    session_ids_for_channel_selection=np.array(
        [
            0,
            1,
            2,
            3,
            4,
            5,
        ]
    ),
    neural_data="lfp",
    dataset="allMUA",
    avg_time= args.avg_time,
    standardize_data=1,
    trial_averaged=False,
)

data_cfg = cli_data_parser(data_cfg)
print(data_cfg)

decode_cfg = vars(args)

with open(decode_cfg["rnn_config"]) as f:
    rnn_cfg = yaml.safe_load(f)
print("loaded rnn config:")
pprint(rnn_cfg)

"""assert not (data_cfg["standardize_data"] and decode_cfg["temporal_diff"]), (
    "standardize_data and temporal_diff cannot both be enabled."
)"""
assert not (decode_cfg["avg_input"] and decode_cfg["avg_input_n_steps"] is None), (
    "--avg-input-n-steps must be set when --avg-input is enabled."
)

assert not (decode_cfg["avg_input"] and decode_cfg["avg_input_phases"] is not None), (
    "--avg-input and --avg-input-phases are mutually exclusive controls."
)
assert not (decode_cfg["temporal_diff"] and decode_cfg["avg_input_phases"] is not None), (
    "--avg-input-phases collapses fine-grained time before temporal_diff could act on it; "
    "combining them isn't meaningful."
)

assert not (decode_cfg["shuffle_phase_order"] and decode_cfg["avg_input_phases"] is None), (
    "--shuffle-phase-order only makes sense together with --avg-input-phases."
)

# set the seed and pass it to CV. This allows to get the same splits when
# loading the results
seed = 42
decode_cfg["seed"] = seed
decode_cfg["cv"] = crossvalidation.ImageStratifiedShuffleSplit(5, random_state=seed)

savedir = path.join("results", "rnn_decoding", "phases", decode_cfg["run_name"])
svgdir = path.join(savedir, "svg")
pngdir = path.join(savedir, "png")

os.makedirs(svgdir, exist_ok=True)
os.makedirs(pngdir, exist_ok=True)

print("running decoding analysis with params:")
print("--------------------------------------------- DATA")
pprint(data_cfg)  # shows content of arrays
print("--------------------------------------------- DECODING")
show_struct(decode_cfg)  # shows shape of arrays
print("---------------------------------------------")


# -------------------------------------- load data (V4 + IT)

print("\n" + "="*80)
print("LOADING V4 DATA (ROI 2)")
print("="*80)

data_cfg_v4 = data_cfg.copy()
data_cfg_v4["rois"] = np.array([2])  # V4

time_v4, X_v4, y_v4, groups_v4, im_number_v4, sess_idx_v4, info_v4, data_strs_v4, h5_v4 = load_data(
    data_cfg_v4
)
X_v4, groups_v4 = process_data(X_v4, sess_idx_v4, im_number_v4, groups_v4, data_cfg_v4)
print(f"V4 loaded: {X_v4.shape}")

print("\n" + "="*80)
print("LOADING IT DATA (ROI 3)")
print("="*80)

data_cfg_it = data_cfg.copy()
data_cfg_it["rois"] = np.array([3])  # IT

time_it, X_it, y_it, groups_it, im_number_it, sess_idx_it, info_it, data_strs_it, h5_it = load_data(
    data_cfg_it
)
X_it, groups_it = process_data(X_it, sess_idx_it, im_number_it, groups_it, data_cfg_it)
print(f"IT loaded: {X_it.shape}")

# Verify alignment
assert np.array_equal(time_v4, time_it), "Time arrays don't match!"
assert np.array_equal(y_v4, y_it), "Labels don't match!"
assert np.array_equal(groups_v4, groups_it), "Groups don't match!"
print("✓ V4 and IT aligned\n")

# Use shared metadata
time = time_v4
X_original_v4 = X_v4.copy()
X_original_it = X_it.copy()
y = y_v4
groups = groups_v4
data_strs = data_strs_v4  # metadata

# ============================================================
# CONCATENATE CHANNELS (V4 + IT)
# ============================================================
print("="*80)
print("CONCATENATING V4 AND IT CHANNELS")
print("="*80)
# X_v4 shape: [trials, channels_v4, time]
# X_it shape: [trials, channels_it, time]
X = np.concatenate([X_v4, X_it], axis=1)  # [trials, channels_v4 + channels_it, time]
print(f"V4 channels: {X_v4.shape[1]}")
print(f"IT channels: {X_it.shape[1]}")
print(f"Combined channels: {X.shape[1]}")
print(f"Combined X shape: {X.shape}")
print("="*80 + "\n")

# ============================================================
# NOW PROCEED WITH NORMAL TIME WINDOW SELECTION
# ============================================================

if decode_cfg["avg_input_phases"]:
    n_phases = decode_cfg["avg_input_phases"]

    window_mask = (time >= decode_cfg["decode_time_first"]) & (time < decode_cfg["decode_time_last"])
    X_window = X[:, :, window_mask]                    # [trials, channels, raw_time]
    X_window = np.transpose(X_window, (0, 2, 1))        # [trials, raw_time, channels]

    n_raw = X_window.shape[1]
    if n_raw < n_phases:
        raise ValueError(
            f"--avg-input-phases={n_phases} needs at least that many raw timepoints "
            f"in [{decode_cfg['decode_time_first']}, {decode_cfg['decode_time_last']}), "
            f"but only {n_raw} are available at this --avg-time."
        )

    chunks = np.array_split(X_window, n_phases, axis=1)
    X_seq = np.stack([c.mean(axis=1) for c in chunks], axis=1)  # [trials, n_phases, channels]

    if decode_cfg["shuffle_phase_order"]:
        # Independent random permutation of the phase axis, per trial.
        # This keeps exactly the same set of values feeding the GRU (same
        # sequence length, same per-timestep content) but destroys real
        # temporal order -- isolates "more recurrent steps help regardless
        # of content" from "the GRU is using genuine dynamics."
        rng = np.random.default_rng(seed)  # reuse your existing seed for reproducibility
        n_trials_local = X_seq.shape[0]
        for i in range(n_trials_local):
            perm = rng.permutation(n_phases)
            X_seq[i] = X_seq[i, perm]
        print(f"shuffle_phase_order: permuted {n_phases}-step sequence order independently per trial")

    phase_edges = np.linspace(decode_cfg["decode_time_first"], decode_cfg["decode_time_last"], n_phases + 1)
    decode_cfg["decoding_times"] = (phase_edges[:-1] + phase_edges[1:]) / 2  # phase centers
    decode_cfg["effective_bin_size_ms"] = (decode_cfg["decode_time_last"] - decode_cfg["decode_time_first"]) / n_phases

    print(f"avg_input_phases={n_phases}: sequence shape {X_seq.shape}, "
          f"effective bin size ~{decode_cfg['effective_bin_size_ms']:.1f} ms")

else:
    target_times = np.arange(
        decode_cfg["decode_time_first"],
        decode_cfg["decode_time_last"],
        decode_cfg["decode_time_step"],
    )
    time_mask = np.isin(time, target_times)
    decode_cfg["decoding_times"] = time[time_mask]
    X_seq = X[:, :, time_mask]              # [trials, channels, time]
    X_seq = np.transpose(X_seq, (0, 2, 1))  # [trials, time, channels]

    # ============ ADD THIS BLOCK ============
    if decode_cfg["shuffle_phase_order"]:  # Reuse the flag for full resolution too
        print("Shuffling full-resolution time axis...")
        rng = np.random.default_rng(seed)
        n_trials_local = X_seq.shape[0]
        n_time_local = X_seq.shape[1]
        for i in range(n_trials_local):
            perm = rng.permutation(n_time_local)
            X_seq[i] = X_seq[i, perm, :]  # Shuffle the time axis
        print(f"Full-resolution time sequence order randomized ({n_time_local} timesteps per trial)")
    # ======================================

    if decode_cfg["avg_input"]:
        X_avg = X_seq.mean(axis=1, keepdims=True)  # [trials, 1, channels]
        X_seq = np.repeat(X_avg, decode_cfg["avg_input_n_steps"], axis=1)
        print(f"avg_input: averaged over time, repeated for {decode_cfg['avg_input_n_steps']} steps")

print(f"X_seq: {X_seq.shape}  (trials x time x channels)")

roi_str, arr_str, sess_str = data_strs

results_fname = "results.pkl"
resultspath = path.join(savedir, results_fname)

unique_y = np.sort(np.unique(y))
shared_label_encoder = LabelEncoder(y)

# patch rnn_cfg with data-derived dimensions
n_trials, n_time, n_channels = X_seq.shape
n_classes = len(unique_y)
rnn_cfg["rnn_params"]["input_size"] = n_channels
rnn_cfg["classifier_params"]["out_features"] = n_classes
print(f"patched rnn_cfg: input_size={n_channels}, out_features={n_classes}")

# check whether this file already exists and exit without error if it does.
if path.exists(resultspath):
    print("RUN ALREADY EXISTS. EXITING.")
    sys.exit(0)

print("will save results to:", resultspath)

# ---------------------------------------- train RNN decoder

# keys passed directly to GRU_Decoder constructor
MODEL_KEYS = (
    "rnn_params",
    "classifier_params",
    "proj_dim",
    "dropout_p",
    "loss_at_last_timestep",
    "device",
    "patience",
)

np.random.seed(seed)
torch.manual_seed(seed)

fold_accuracies = []  # best val acc per fold (scalar)
fold_splits = []  # (train_idx, test_idx) per fold

for cv_split_idx, (train_idx, test_idx) in enumerate(
    decode_cfg["cv"].split(X_seq, y, groups=groups)
):
    print("\n" * 3)
    print(f"--------------- STARTING SPLIT {cv_split_idx + 1}")

    if decode_cfg["temporal_diff"]:
        # temporal difference + per-session z-score: [trials, time-1, channels]
        X_diff = X_seq[:, 1:, :] - X_seq[:, :-1, :]

        sess_idx_train = sess_idx[train_idx]
        sess_idx_test = sess_idx[test_idx]

        X_train = np.full_like(X_diff[train_idx], np.nan)
        X_test = np.full_like(X_diff[test_idx], np.nan)

        for s in np.unique(sess_idx):
            print(f"  session {s}", end=" ")
            sess_mask_train = sess_idx_train == s
            sess_mask_test = sess_idx_test == s

            Xtrain_z, z_stats = zscore_over_time(X_diff[train_idx][sess_mask_train])
            Xtest_z, _ = zscore_over_time(X_diff[test_idx][sess_mask_test], z_stats)

            X_train[sess_mask_train] = Xtrain_z
            X_test[sess_mask_test] = Xtest_z

        print()
        assert not np.isnan(X_train).any()
        assert not np.isnan(X_test).any()
    else:
        X_train = X_seq[train_idx]
        X_test = X_seq[test_idx]

    print(f"  X_train: {X_train.shape}, X_test: {X_test.shape}")

    dset_train = TrialDataset(
        X_train,
        y[train_idx],
        shuffle_time=decode_cfg["shuffle_time"],
        label_encoder=shared_label_encoder,
    )
    dset_test = TrialDataset(
        X_test,
        y[test_idx],
        shuffle_time=False,
        label_encoder=shared_label_encoder,
    )

    wandb_base_name = decode_cfg.get("wandb_name") or results_fname[:-4]

    # Always append split number
    full_wandb_name = f"{wandb_base_name}-split_{cv_split_idx}"

    wandb.init(
        project="miniTHINGS_rnn_decoding",
        name=full_wandb_name,
        reinit=True,
        config={
            **rnn_cfg,
            **data_cfg,
            "temporal_diff": decode_cfg["temporal_diff"],
            "shuffle_time": decode_cfg["shuffle_time"],
            "decoding_times": decode_cfg["decoding_times"].tolist(),
            "split": cv_split_idx,
        },
    )

    model = GRU_Decoder(**{k: rnn_cfg[k] for k in MODEL_KEYS})
    model.to(rnn_cfg["device"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=rnn_cfg["lr"], weight_decay=rnn_cfg["weight_decay"]
    )

    dloader_train = DataLoader(
        dset_train, batch_size=rnn_cfg["batch_size"], shuffle=True
    )
    dloader_test = DataLoader(
        dset_test, batch_size=rnn_cfg["batch_size"], shuffle=False
    )

    model.train_model(dloader_train, dloader_test, rnn_cfg["n_epochs"], optimizer)
    wandb.finish()
    fold_accuracies.append(model.best_val.item())
    fold_splits.append((train_idx, test_idx))
    print(f"\n  fold {cv_split_idx + 1} best val acc: {model.best_val:.4f}")

    model_fname = f"model_fold_{cv_split_idx}.pt"
    torch.save(model, path.join(savedir, model_fname))

print("\n" + "=" * 80)
print("Computing per-timepoint accuracies on test set...")
print("=" * 80)

from sklearn.metrics import recall_score, balanced_accuracy_score

balanced_accuracies_per_fold = []  # [n_folds, n_times, n_classes]
overall_accuracies_per_fold = []  # [n_folds, n_times]

for fold_idx in range(len(fold_splits)):
    train_idx, test_idx = fold_splits[fold_idx]

    print(f"\nFold {fold_idx + 1}/{len(fold_splits)}:")
    print(f"  test set: {len(test_idx)} trials")

    # ---- Load fold's model
    model_fname = f"model_fold_{fold_idx}.pt"
    model = torch.load(path.join(savedir, model_fname), weights_only=False)
    model.eval()

    # ---- Get test data for this fold
    X_test_fold = X_seq[test_idx]
    y_test_fold = y[test_idx]

    # ---- Run inference
    with torch.no_grad():
        X_test_tensor = torch.from_numpy(X_test_fold).float().to(rnn_cfg["device"])
        outputs = model(X_test_tensor)
        predictions = torch.argmax(outputs, dim=-1).cpu().numpy()  # [trials, time]

    # ---- Convert predictions (integers) to labels (strings)
    predictions_as_labels = np.array(
        [[shared_label_encoder.classes[int(p)] for p in predictions[:, t]]
         for t in range(predictions.shape[1])]
    ).T  # -> [trials, time] of strings

    true_labels = y_test_fold  # [trials] of strings

    # Quick sanity check
    mid_t = predictions.shape[1] // 2
    raw_acc_mid = (predictions_as_labels[:, mid_t] == true_labels).mean()
    chance_level = 1.0 / len(shared_label_encoder.classes)
    print(f"  [sanity check] raw accuracy at mid-timepoint: {raw_acc_mid * 100:.2f}% "
          f"(chance = {chance_level * 100:.2f}%)")

    # ---- Compute TWO metrics per timepoint (NO confusion matrices)
    fold_ba_per_cat = []  # [n_times, n_classes]
    fold_ba_overall = []  # [n_times]

    for t in range(predictions.shape[1]):
        # Per-category recall (for 1vsAllAnalysis.py)
        ba_per_cat = recall_score(  # <--- Make sure this parenthesis is here!
            true_labels,
            predictions_as_labels[:, t],
            labels=shared_label_encoder.classes,
            average=None,
            zero_division=0
        )  # <--- Close parenthesis
        fold_ba_per_cat.append(ba_per_cat)

        # Overall balanced accuracy (for compare_models.py)
        ba_overall = balanced_accuracy_score(
            true_labels,
            predictions_as_labels[:, t]
        )
        fold_ba_overall.append(ba_overall)

    fold_ba_per_cat = np.array(fold_ba_per_cat)  # [n_times, n_classes]
    fold_ba_overall = np.array(fold_ba_overall)  # [n_times]

    balanced_accuracies_per_fold.append(fold_ba_per_cat)
    overall_accuracies_per_fold.append(fold_ba_overall)

    print(f"  per-category recall shape: {fold_ba_per_cat.shape}")
    print(f"  peak overall BA: {fold_ba_overall.max():.4f}")

# ---- Average across folds
balanced_accuracies_per_fold = np.array(balanced_accuracies_per_fold)  # [n_folds, n_times, n_classes]
overall_accuracies_per_fold = np.array(overall_accuracies_per_fold)  # [n_folds, n_times]

balanced_accuracies_avg = balanced_accuracies_per_fold.mean(axis=0)  # [n_times, n_classes]
overall_accuracies_avg = overall_accuracies_per_fold.mean(axis=0)  # [n_times]

print(f"\nAveraged results:")
print(f"  Per-category recall shape: {balanced_accuracies_avg.shape}")
print(f"  Overall balanced accuracy shape: {overall_accuracies_avg.shape}")
print(f"  Peak overall BA: {overall_accuracies_avg.max():.4f}")
print(f"  Mean overall BA: {overall_accuracies_avg.mean():.4f}")

# ========================================== SAVE RESULTS

saved_times = (
    decode_cfg["decoding_times"][1:]
    if decode_cfg["temporal_diff"]
    else decode_cfg["decoding_times"]
)

results = {
    # ---- Per-category recall (for 1vsAllAnalysis.py semantic group analysis)
    "rdms": balanced_accuracies_avg,  # [n_times, n_classes]

    # ---- Overall balanced accuracy (for compare_models.py model comparison)
    "balanced_accuracy": overall_accuracies_avg,  # [n_times]

    "peak_validation_accuracy": np.mean(fold_accuracies),

    # ---- Metadata
    "times": saved_times,
    "categories": shared_label_encoder.classes,
    "n_folds": len(fold_splits),
    "accuracies_per_fold": np.array(fold_accuracies),
    "fold_splits": fold_splits,
    "data_cfg": data_cfg,
    "decode_cfg": decode_cfg,
    "rnn_cfg": rnn_cfg,
    "git_hashes": git_hashes,
}

with open(resultspath, "wb") as f:
    pkl.dump(results, f)

print(f"\n✓ Saved results to: {resultspath}")
print(f"  Keys: {list(results.keys())}")
print("=" * 80)