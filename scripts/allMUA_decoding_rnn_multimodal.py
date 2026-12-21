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

# ============================================================================
# NEW: Add this entire block BEFORE the argparse section
# ============================================================================

import torch
import torch.nn as nn


class DualModalityTrialDataset(torch.utils.data.Dataset):
    """
    Dataset that yields V4 and IT data together.
    CRITICAL: This replaces the old TrialDataset for multimodal training.
    """

    def __init__(self, X_v4, X_it, y, label_encoder, shuffle_time=False):
        """
        Args:
            X_v4: numpy array of shape [n_trials, n_time, n_channels]
            X_it: numpy array of shape [n_trials, n_time, n_channels]
            y: numpy array of shape [n_trials] with category labels (strings)
            label_encoder: LabelEncoder instance for encoding labels
            shuffle_time: bool, whether to shuffle time axis during training
        """
        self.X_v4 = X_v4
        self.X_it = X_it
        self.y = y
        self.label_encoder = label_encoder
        self.shuffle_time = shuffle_time

        assert X_v4.shape[0] == X_it.shape[0], \
            f"V4 trials {X_v4.shape[0]} != IT trials {X_it.shape[0]}"
        assert X_v4.shape[1] == X_it.shape[1], \
            f"V4 timepoints {X_v4.shape[1]} != IT timepoints {X_it.shape[1]}"
        # Channels can be different!

    def __len__(self):
        return len(self.X_v4)

    def __getitem__(self, idx):
        # Load V4 and IT data for this trial
        x_v4 = torch.from_numpy(self.X_v4[idx]).float()  # [time, channels_v4]
        x_it = torch.from_numpy(self.X_it[idx]).float()  # [time, channels_it]

        # Optional: shuffle time axis (same permutation for both to keep them aligned)
        if self.shuffle_time:
            perm = torch.randperm(x_v4.shape[0])
            x_v4 = x_v4[perm]
            x_it = x_it[perm]

        # Encode the label
        y_label = self.y[idx]  # e.g., "cat" (string)
        # label_encoder.encode() expects a LIST of labels, returns array
        y_encoded = self.label_encoder.encode([y_label])[0]  # ← wrap in list, extract scalar
        y_encoded = torch.tensor(y_encoded, dtype=torch.long)

        # Return THREE things (not two!)
        return x_v4, x_it, y_encoded


class MultimodalLateFusionModel(nn.Module):
    """
    Late Fusion architecture that outputs predictions at EVERY timepoint.
    Two independent GRUs (V4 and IT) process sequences in parallel.
    At each timepoint, their hidden states are concatenated and classified.

    Output shape: [Batch, Time, num_classes] - SAME as unimodal GRU_Decoder
    """

    def __init__(self,
                 v4_input_dim: int,
                 it_input_dim: int,
                 gru_hidden_dim: int,
                 fusion_fc_dim: int,
                 output_classes: int,
                 device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")):
        super().__init__()
        self.device = device

        print(f"[MultimodalLateFusionModel] Initializing on {self.device}")
        print(f"  V4 input dim: {v4_input_dim}")
        print(f"  IT input dim: {it_input_dim}")
        print(f"  GRU hidden dim: {gru_hidden_dim}")
        print(f"  Fusion FC dim: {fusion_fc_dim}")
        print(f"  Output classes: {output_classes}")

        # --- Expert 1: V4 Encoder ---
        # This processes the entire V4 sequence and outputs hidden states at every timepoint
        self.gru_v4 = nn.GRU(
            input_size=v4_input_dim,
            hidden_size=gru_hidden_dim,
            batch_first=True
        )

        # --- Expert 2: IT Encoder ---
        # This processes the entire IT sequence and outputs hidden states at every timepoint
        self.gru_it = nn.GRU(
            input_size=it_input_dim,
            hidden_size=gru_hidden_dim,
            batch_first=True
        )

        # --- Fusion Layer (The Manager) ---
        # After concatenating two [Batch, Time, gru_hidden_dim] sequences,
        # we get [Batch, Time, 2*gru_hidden_dim]. This FC layer processes at each timepoint.
        fusion_input_dim = gru_hidden_dim * 2
        self.fusion_fc = nn.Linear(fusion_input_dim, fusion_fc_dim)
        self.relu = nn.ReLU()

        # --- Classifier Head ---
        # Outputs predictions at each timepoint
        self.classifier = nn.Linear(fusion_fc_dim, output_classes)

    def forward(self, v4_inputs: torch.Tensor, it_inputs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            v4_inputs: [Batch, Time, V4_Channels]
            it_inputs: [Batch, Time, IT_Channels]

        Returns:
            output: [Batch, Time, num_classes] - predictions at every timepoint
        """
        # --- Process V4 Stream ---
        # output shape: [Batch, Time, gru_hidden_dim]
        # hidden_state shape: [1, Batch, gru_hidden_dim] (we ignore this)
        v4_output, _ = self.gru_v4(v4_inputs)  # [Batch, Time, gru_hidden_dim]

        # --- Process IT Stream ---
        it_output, _ = self.gru_it(it_inputs)  # [Batch, Time, gru_hidden_dim]

        # --- Fuse the Two Expert Outputs at EVERY TIMEPOINT ---
        # Concatenate along the hidden dimension (dim=2)
        h_combined = torch.cat((v4_output, it_output), dim=2)  # [Batch, Time, 2*gru_hidden_dim]

        # Apply fusion FC layer at every timepoint
        # Reshape to [Batch*Time, 2*gru_hidden_dim]
        batch_size, time_steps, hidden_size = h_combined.shape
        h_combined_flat = h_combined.reshape(batch_size * time_steps, hidden_size)
        h_fused_flat = self.relu(self.fusion_fc(h_combined_flat))  # [Batch*Time, fusion_fc_dim]

        # Reshape back to [Batch, Time, fusion_fc_dim]
        h_fused = h_fused_flat.reshape(batch_size, time_steps, -1)

        # --- Final Classification at EVERY TIMEPOINT ---
        # Reshape for classification
        h_fused_flat = h_fused.reshape(batch_size * time_steps, -1)
        output_flat = self.classifier(h_fused_flat)  # [Batch*Time, num_classes]

        # Reshape back to [Batch, Time, num_classes]
        output = output_flat.reshape(batch_size, time_steps, -1)

        return output


# ============================================================================
# END OF NEW MODEL CLASSES
# ============================================================================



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

assert not (data_cfg["standardize_data"] and decode_cfg["temporal_diff"]), (
    "standardize_data and temporal_diff cannot both be enabled."
)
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

savedir = path.join("results", "rnn_decoding", "multimodal", decode_cfg["run_name"])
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


# -------------------------------------- load data
# -------------------------------------- load data for BOTH V4 and IT

# ============================================================
# LOAD V4 DATA
# ============================================================
print("\n" + "="*80)
print("LOADING V4 DATA")
print("="*80)

data_cfg_v4 = data_cfg.copy()
data_cfg_v4["rois"] = np.array([2])  # V4

time_v4, X_v4, y_v4, groups_v4, im_number_v4, sess_idx_v4, info_v4, data_strs_v4, h5_v4 = load_data(
    data_cfg_v4
)
X_v4, groups_v4 = process_data(X_v4, sess_idx_v4, im_number_v4, groups_v4, data_cfg_v4)

# ============================================================
# LOAD IT DATA
# ============================================================
print("\n" + "="*80)
print("LOADING IT DATA")
print("="*80)

data_cfg_it = data_cfg.copy()
data_cfg_it["rois"] = np.array([3])  # IT

time_it, X_it, y_it, groups_it, im_number_it, sess_idx_it, info_it, data_strs_it, h5_it = load_data(
    data_cfg_it
)
X_it, groups_it = process_data(X_it, sess_idx_it, im_number_it, groups_it, data_cfg_it)

# ============================================================
# VERIFY ALIGNMENT (before time selection)
# ============================================================
assert np.array_equal(time_v4, time_it), \
    "Time arrays don't match between V4 and IT!"
assert np.array_equal(sess_idx_v4, sess_idx_it), \
    "Session indices don't match between V4 and IT!"

print(f"✓ Time/session indices aligned")
print(f"  V4 raw shape: {X_v4.shape}")
print(f"  IT raw shape: {X_it.shape}")

time = time_v4
y = y_v4
groups = groups_v4

# ============================================================
# TIME WINDOW SELECTION (NOW creates X_seq_v4 and X_seq_it)
# ============================================================

if decode_cfg["avg_input_phases"]:
    n_phases = decode_cfg["avg_input_phases"]

    window_mask_v4 = (time_v4 >= decode_cfg["decode_time_first"]) & (time_v4 < decode_cfg["decode_time_last"])
    X_window_v4 = X_v4[:, :, window_mask_v4]
    X_window_v4 = np.transpose(X_window_v4, (0, 2, 1))

    window_mask_it = (time_it >= decode_cfg["decode_time_first"]) & (time_it < decode_cfg["decode_time_last"])
    X_window_it = X_it[:, :, window_mask_it]
    X_window_it = np.transpose(X_window_it, (0, 2, 1))

    n_raw = X_window_v4.shape[1]
    if n_raw < n_phases:
        raise ValueError(
            f"--avg-input-phases={n_phases} needs at least that many raw timepoints "
            f"in [{decode_cfg['decode_time_first']}, {decode_cfg['decode_time_last']}), "
            f"but only {n_raw} are available at this --avg-time."
        )

    chunks_v4 = np.array_split(X_window_v4, n_phases, axis=1)
    X_seq_v4 = np.stack([c.mean(axis=1) for c in chunks_v4], axis=1)

    chunks_it = np.array_split(X_window_it, n_phases, axis=1)
    X_seq_it = np.stack([c.mean(axis=1) for c in chunks_it], axis=1)

    if decode_cfg["shuffle_phase_order"]:
        rng = np.random.default_rng(seed)
        n_trials_local = X_seq_v4.shape[0]
        for i in range(n_trials_local):
            perm = rng.permutation(n_phases)
            X_seq_v4[i] = X_seq_v4[i, perm]
            X_seq_it[i] = X_seq_it[i, perm]
        print(f"shuffle_phase_order: permuted {n_phases}-step sequence order independently per trial")

    phase_edges = np.linspace(decode_cfg["decode_time_first"], decode_cfg["decode_time_last"], n_phases + 1)
    decode_cfg["decoding_times"] = (phase_edges[:-1] + phase_edges[1:]) / 2
    decode_cfg["effective_bin_size_ms"] = (decode_cfg["decode_time_last"] - decode_cfg["decode_time_first"]) / n_phases

    print(f"avg_input_phases={n_phases}: sequence shape {X_seq_v4.shape}, "
          f"effective bin size ~{decode_cfg['effective_bin_size_ms']:.1f} ms")
else:
    target_times = np.arange(
        decode_cfg["decode_time_first"],
        decode_cfg["decode_time_last"],
        decode_cfg["decode_time_step"],
    )

    time_mask_v4 = np.isin(time_v4, target_times)
    X_seq_v4 = X_v4[:, :, time_mask_v4]  # [trials, channels, time]
    X_seq_v4 = np.transpose(X_seq_v4, (0, 2, 1))  # [trials, time, channels]

    time_mask_it = np.isin(time_it, target_times)
    X_seq_it = X_it[:, :, time_mask_it]  # [trials, channels, time]
    X_seq_it = np.transpose(X_seq_it, (0, 2, 1))  # [trials, time, channels]

    decode_cfg["decoding_times"] = time_v4[time_mask_v4]

    if decode_cfg["avg_input"]:
        X_avg_v4 = X_seq_v4.mean(axis=1, keepdims=True)
        X_seq_v4 = np.repeat(X_avg_v4, decode_cfg["avg_input_n_steps"], axis=1)

        X_avg_it = X_seq_it.mean(axis=1, keepdims=True)
        X_seq_it = np.repeat(X_avg_it, decode_cfg["avg_input_n_steps"], axis=1)

        print(f"avg_input: averaged over time, repeated for {decode_cfg['avg_input_n_steps']} steps")

    print(f"\nFinal sequence shapes:")
    print(f"  X_seq_v4: {X_seq_v4.shape}  (trials x time x channels)")
    print(f"  X_seq_it: {X_seq_it.shape}  (trials x time x channels)")

# ============================================================
# NOW VERIFY X_seq_v4 and X_seq_it ARE ALIGNED
# ============================================================
print("\n" + "="*80)
print("VERIFICATION: X_seq_v4 and X_seq_it Shapes")
print("="*80)

assert X_seq_v4.shape[0] == X_seq_it.shape[0], \
    f"V4 trials {X_seq_v4.shape[0]} != IT trials {X_seq_it.shape[0]}"
assert X_seq_v4.shape[1] == X_seq_it.shape[1], \
    f"V4 timepoints {X_seq_v4.shape[1]} != IT timepoints {X_seq_it.shape[1]}"

print(f"✓ V4 and IT shapes match (trials & timepoints):")
print(f"  V4: {X_seq_v4.shape} (trials={X_seq_v4.shape[0]}, time={X_seq_v4.shape[1]}, channels={X_seq_v4.shape[2]})")
print(f"  IT: {X_seq_it.shape} (trials={X_seq_it.shape[0]}, time={X_seq_it.shape[1]}, channels={X_seq_it.shape[2]})")
print("=" * 80)


roi_str, arr_str, sess_str = data_strs_v4  # V4 and IT have same data_strs anyway

results_fname = "results.pkl"
resultspath = path.join(savedir, results_fname)

unique_y = np.sort(np.unique(y))
shared_label_encoder = LabelEncoder(y)

# patch rnn_cfg with data-derived dimensions
print("\n" + "="*80)
print("PATCHING RNN CONFIGURATION")
print("="*80)

n_trials_v4, n_time_v4, n_channels_v4 = X_seq_v4.shape
n_trials_it, n_time_it, n_channels_it = X_seq_it.shape
n_classes = len(unique_y)

print(f"V4 shape: {X_seq_v4.shape} -> {n_channels_v4} channels")
print(f"IT shape: {X_seq_it.shape} -> {n_channels_it} channels")
print(f"Classes: {n_classes}")

# For multimodal, we need to store both input dimensions
rnn_cfg["v4_input_dim"] = n_channels_v4
rnn_cfg["it_input_dim"] = n_channels_it
rnn_cfg["gru_hidden_dim"] = rnn_cfg["rnn_params"].get("hidden_size", 256)
rnn_cfg["fusion_fc_dim"] = 128  # You can tune this value
rnn_cfg["output_classes"] = n_classes

print(f"Multimodal config:")
print(f"  v4_input_dim: {rnn_cfg['v4_input_dim']}")
print(f"  it_input_dim: {rnn_cfg['it_input_dim']}")
print(f"  gru_hidden_dim: {rnn_cfg['gru_hidden_dim']}")
print(f"  fusion_fc_dim: {rnn_cfg['fusion_fc_dim']}")
print(f"  output_classes: {rnn_cfg['output_classes']}")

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
        decode_cfg["cv"].split(X_seq_v4, y, groups=groups)
):
    print("\n" * 3)
    print(f"--------------- STARTING SPLIT {cv_split_idx + 1}")

    # ============================================================
    # TEMPORAL DIFFERENCING (If Enabled)
    # ============================================================
    if decode_cfg["temporal_diff"]:
        # Temporal difference + per-session z-score: [trials, time-1, channels]
        X_diff_v4 = X_seq_v4[:, 1:, :] - X_seq_v4[:, :-1, :]
        X_diff_it = X_seq_it[:, 1:, :] - X_seq_it[:, :-1, :]

        sess_idx_train = sess_idx[train_idx]
        sess_idx_test = sess_idx[test_idx]

        X_train_v4 = np.full_like(X_diff_v4[train_idx], np.nan)
        X_test_v4 = np.full_like(X_diff_v4[test_idx], np.nan)

        X_train_it = np.full_like(X_diff_it[train_idx], np.nan)
        X_test_it = np.full_like(X_diff_it[test_idx], np.nan)

        for s in np.unique(sess_idx):
            print(f"  session {s}", end=" ")
            sess_mask_train = sess_idx_train == s
            sess_mask_test = sess_idx_test == s

            # V4 z-scoring
            Xtrain_z_v4, z_stats_v4 = zscore_over_time(X_diff_v4[train_idx][sess_mask_train])
            Xtest_z_v4, _ = zscore_over_time(X_diff_v4[test_idx][sess_mask_test], z_stats_v4)
            X_train_v4[sess_mask_train] = Xtrain_z_v4
            X_test_v4[sess_mask_test] = Xtest_z_v4

            # IT z-scoring
            Xtrain_z_it, z_stats_it = zscore_over_time(X_diff_it[train_idx][sess_mask_train])
            Xtest_z_it, _ = zscore_over_time(X_diff_it[test_idx][sess_mask_test], z_stats_it)
            X_train_it[sess_mask_train] = Xtrain_z_it
            X_test_it[sess_mask_test] = Xtest_z_it

        print()
        assert not np.isnan(X_train_v4).any()
        assert not np.isnan(X_test_v4).any()
        assert not np.isnan(X_train_it).any()
        assert not np.isnan(X_test_it).any()
    else:
        X_train_v4 = X_seq_v4[train_idx]
        X_test_v4 = X_seq_v4[test_idx]

        X_train_it = X_seq_it[train_idx]
        X_test_it = X_seq_it[test_idx]

    print(f"  X_train_v4: {X_train_v4.shape}, X_test_v4: {X_test_v4.shape}")
    print(f"  X_train_it: {X_train_it.shape}, X_test_it: {X_test_it.shape}")

    # ============================================================
    # CREATE DUAL-MODALITY DATASETS
    # ============================================================
    dset_train = DualModalityTrialDataset(
        X_train_v4,
        X_train_it,
        y[train_idx],
        shuffle_time=decode_cfg["shuffle_time"],
        label_encoder=shared_label_encoder,
    )
    dset_test = DualModalityTrialDataset(
        X_test_v4,
        X_test_it,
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

    # ============================================================
    # INSTANTIATE MULTIMODAL MODEL
    # ============================================================
    model = MultimodalLateFusionModel(
        v4_input_dim=rnn_cfg["v4_input_dim"],
        it_input_dim=rnn_cfg["it_input_dim"],
        gru_hidden_dim=rnn_cfg["gru_hidden_dim"],
        fusion_fc_dim=rnn_cfg["fusion_fc_dim"],
        output_classes=rnn_cfg["output_classes"],
        device=rnn_cfg["device"]
    )
    model.to(rnn_cfg["device"])

    print(f"Model instantiated and moved to {rnn_cfg['device']}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=rnn_cfg["lr"], weight_decay=rnn_cfg["weight_decay"]
    )

    dloader_train = DataLoader(
        dset_train, batch_size=rnn_cfg["batch_size"], shuffle=True
    )
    dloader_test = DataLoader(
        dset_test, batch_size=rnn_cfg["batch_size"], shuffle=False
    )

    # ============================================================
    # ============================================================
    # CUSTOM TRAINING LOOP FOR MULTIMODAL MODEL
    # ============================================================
    print(f"\n  Starting training for {rnn_cfg['n_epochs']} epochs...")

    criterion = torch.nn.CrossEntropyLoss()
    best_val_acc = 0.0
    patience_counter = 0
    patience = rnn_cfg.get("patience", 10)

    for epoch in range(rnn_cfg["n_epochs"]):
        # --- Training Phase ---
        model.train()
        train_loss = 0.0
        train_batch_count = 0

        for v4_batch, it_batch, y_batch in dloader_train:
            v4_batch = v4_batch.to(rnn_cfg["device"])  # [batch, time, channels]
            it_batch = it_batch.to(rnn_cfg["device"])  # [batch, time, channels]
            y_batch = y_batch.to(rnn_cfg["device"])  # [batch]

            optimizer.zero_grad()

            # Forward pass with BOTH inputs
            outputs = model(v4_batch, it_batch)  # [batch, time, num_classes]

            # Compute loss at EVERY timepoint (same as unimodal)
            # Reshape for loss computation
            batch_size, time_steps, num_classes = outputs.shape
            outputs_flat = outputs.reshape(batch_size * time_steps, num_classes)
            y_batch_flat = y_batch.unsqueeze(1).expand(-1, time_steps).reshape(-1)

            loss = criterion(outputs_flat, y_batch_flat)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_batch_count += 1

        avg_train_loss = train_loss / train_batch_count

        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        val_batch_count = 0

        with torch.no_grad():
            for v4_batch, it_batch, y_batch in dloader_test:
                v4_batch = v4_batch.to(rnn_cfg["device"])
                it_batch = it_batch.to(rnn_cfg["device"])
                y_batch = y_batch.to(rnn_cfg["device"])

                # Forward pass with BOTH inputs
                outputs = model(v4_batch, it_batch)  # [batch, time, num_classes]

                # Compute loss at EVERY timepoint
                batch_size, time_steps, num_classes = outputs.shape
                outputs_flat = outputs.reshape(batch_size * time_steps, num_classes)
                y_batch_flat = y_batch.unsqueeze(1).expand(-1, time_steps).reshape(-1)
                loss = criterion(outputs_flat, y_batch_flat)

                # Compute accuracy at LAST timepoint (like unimodal models do)
                preds_last = torch.argmax(outputs[:, -1, :], dim=1)
                batch_acc = (preds_last == y_batch).float().mean().item()

                val_loss += loss.item()
                val_acc += batch_acc
                val_batch_count += 1

        avg_val_loss = val_loss / val_batch_count
        avg_val_acc = val_acc / val_batch_count

        # Print progress
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch + 1}/{rnn_cfg['n_epochs']}: "
                  f"train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}, val_acc={avg_val_acc:.4f}")

        # Early stopping (based on accuracy)
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"    Early stopping at epoch {epoch + 1}")
                break

    print(f"  Training complete. Best val acc: {best_val_acc:.4f}")
    wandb.finish()
    fold_accuracies.append(best_val_acc)
    fold_splits.append((train_idx, test_idx))
    print(f"\n  fold {cv_split_idx + 1} best val acc: {best_val_acc:.4f}")

    model_fname = f"model_fold_{cv_split_idx}.pt"
    torch.save(model, path.join(savedir, model_fname))
    print(f"  Model saved: {model_fname}")

print("\n" + "=" * 80)

print("\n" + "=" * 80)
print("Computing per-timepoint accuracies on test set...")
print("=" * 80)

from sklearn.metrics import recall_score, balanced_accuracy_score

balanced_accuracies_per_fold = []
overall_accuracies_per_fold = []

for fold_idx in range(len(fold_splits)):
    train_idx, test_idx = fold_splits[fold_idx]

    print(f"\nFold {fold_idx + 1}/{len(fold_splits)}:")
    print(f"  test set: {len(test_idx)} trials")

    # Load fold's model
    model_fname = f"model_fold_{fold_idx}.pt"
    model = torch.load(path.join(savedir, model_fname), weights_only=False)
    model.eval()

    # Get test data for this fold
    X_test_fold_v4 = X_seq_v4[test_idx]  # [test_trials, time, channels]
    X_test_fold_it = X_seq_it[test_idx]  # [test_trials, time, channels]
    y_test_fold = y[test_idx]  # [test_trials]

    # Run inference
    with torch.no_grad():
        X_v4_tensor = torch.from_numpy(X_test_fold_v4).float().to(rnn_cfg["device"])
        X_it_tensor = torch.from_numpy(X_test_fold_it).float().to(rnn_cfg["device"])

        outputs = model(X_v4_tensor, X_it_tensor)  # [test_trials, time, num_classes]
        predictions = torch.argmax(outputs, dim=-1).cpu().numpy()  # [test_trials, time]

    # Convert predictions (integers) to labels (strings)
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

    # Compute TWO metrics per timepoint
    fold_ba_per_cat = []  # [n_times, n_classes]
    fold_ba_overall = []  # [n_times]

    for t in range(predictions.shape[1]):
        # Per-category recall
        ba_per_cat = recall_score(
            true_labels,
            predictions_as_labels[:, t],
            labels=shared_label_encoder.classes,
            average=None,
            zero_division=0
        )
        fold_ba_per_cat.append(ba_per_cat)

        # Overall balanced accuracy
        ba_overall = balanced_accuracy_score(
            true_labels,
            predictions_as_labels[:, t]
        )
        fold_ba_overall.append(ba_overall)

    fold_ba_per_cat = np.array(fold_ba_per_cat)
    fold_ba_overall = np.array(fold_ba_overall)

    balanced_accuracies_per_fold.append(fold_ba_per_cat)
    overall_accuracies_per_fold.append(fold_ba_overall)

    print(f"  per-category recall shape: {fold_ba_per_cat.shape}")
    print(f"  peak overall BA: {fold_ba_overall.max():.4f}")

# Average across folds
balanced_accuracies_per_fold = np.array(balanced_accuracies_per_fold)
overall_accuracies_per_fold = np.array(overall_accuracies_per_fold)

balanced_accuracies_avg = balanced_accuracies_per_fold.mean(axis=0)
overall_accuracies_avg = overall_accuracies_per_fold.mean(axis=0)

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