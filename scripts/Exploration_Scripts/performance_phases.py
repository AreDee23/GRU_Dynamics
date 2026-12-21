"""
Compare decoding performance across --avg-input-phases values, for both real
(unshuffled) and shuffled temporal order.

Expects one results.pkl per run, matching the naming pattern produced by the
dynamics-sweep SLURM script:
    monkeyF_rnn_lfp_dynsweep_phases{N}_shuf{0|1}_IT/results.pkl
    monkeyF_rnn_lfp_dynsweep_phasesfull_shuf0_IT/results.pkl   (phases unset -> "full")

Each results.pkl is expected to contain (as saved by allMUA_decoding_rnn_fix.py):
    - "peak_validation_accuracy": float
    - "overall_accuracies_avg": [n_times] array  (per-timepoint balanced accuracy)

Adjust RESULTS_ROOT, RUN_NAME_TEMPLATE, PHASE_VALUES, and METRIC below to match
your actual paths / run names.
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================== SETTINGS
RESULTS_ROOT = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding/phases"

# Must match the run_name pattern used in the SLURM script. "{phase}" is
# replaced with the phase count or the string "full"
RUN_NAME_TEMPLATE = "monkeyF_rnn_lfp_dynsweep_phases{phase}_shuf{shuf}_IT"

# Phase counts to plot on the x-axis. Use "full" as the terminal point.
# Shuffled variants are only expected for phase counts > 1 (see sweep script).
PHASE_VALUES = [1, 2,3,4,5,6,7, 8, 16, 20, 40]

# Which scalar metric to plot per run. Options:
#   "peak"  -> results["peak_validation_accuracy"]
#   "mean"  -> results["overall_accuracies_avg"].mean()
#   "max"   -> results["overall_accuracies_avg"].max()
METRIC = ("mean")

SAVE_PATH = "/share/klab/danthes/rdaubert/GRU/results/model_performance/phases_vs_shuffle_performance_mean_IT.png"


# ============================================================== LOAD
def load_metric(run_name):
    """Return the chosen scalar metric for one run, or None if missing/unreadable."""
    resultspath = os.path.join(RESULTS_ROOT, run_name, "results.pkl")
    if not os.path.exists(resultspath):
        print(f"  MISSING: {resultspath}")
        return None
    try:
        with open(resultspath, "rb") as f:
            results = pickle.load(f)
    except Exception as e:
        print(f"  ERROR loading {resultspath}: {e}")
        return None

    if METRIC == "peak":
        # NOTE: despite the name, this is np.mean(fold_accuracies) in the
        # training script -- the average across CV folds of each fold's best
        # validation accuracy during training. It has nothing to do with the
        # time axis. Most standard single-number metric to compare runs.
        return float(results["peak_validation_accuracy"])
    elif METRIC == "mean":
        # per-timepoint balanced accuracy is stored under "balanced_accuracy",
        # not "overall_accuracies_avg" (that's only the local variable name
        # inside the training script before saving)
        return float(np.mean(results["balanced_accuracy"]))
    elif METRIC == "max":
        # true peak of the per-timepoint accuracy curve
        return float(np.max(results["balanced_accuracy"]))
    else:
        raise ValueError(f"Unknown METRIC: {METRIC}")


def collect_series():
    """Build (x_labels, unshuffled_values, shuffled_values). None where missing."""
    x_labels = []
    unshuffled = []
    shuffled = []

    for phase in PHASE_VALUES:
        x_labels.append(str(phase))

        run_unshuf = RUN_NAME_TEMPLATE.format(phase=phase, shuf=0)
        val_unshuf = load_metric(run_unshuf)
        unshuffled.append(val_unshuf)

        # phases == 1 and fullwholeaverage have no shuffled variant
        if phase == 1 or phase == "fullwholeaverage":
            shuffled.append(None)
        else:
            run_shuf = RUN_NAME_TEMPLATE.format(phase=phase, shuf=1)
            val_shuf = load_metric(run_shuf)
            shuffled.append(val_shuf)

    return x_labels, unshuffled, shuffled


# ============================================================== PLOT
def plot_comparison(x_labels, unshuffled, shuffled):
    x = np.arange(len(x_labels))

    fig, ax = plt.subplots(figsize=(7, 5))

    # unshuffled (real temporal order)
    xs_u = [xi for xi, v in zip(x, unshuffled) if v is not None]
    ys_u = [v for v in unshuffled if v is not None]
    ax.plot(xs_u, ys_u, marker="o", color="#1f77b4", linewidth=2, markersize=7,
            label="Real order (dynamics intact)")

    # shuffled (control)
    xs_s = [xi for xi, v in zip(x, shuffled) if v is not None]
    ys_s = [v for v in shuffled if v is not None]
    if ys_s:
        ax.plot(xs_s, ys_s, marker="s", color="#d62728", linewidth=2, markersize=7,
                linestyle="--", label="Shuffled order (control)")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Number of phases (sequence length)", fontsize=11)
    ax.set_ylabel(f"{METRIC} balanced accuracy", fontsize=11)
    ax.set_title("GRU decoding accuracy vs. phase count\n(real vs. shuffled temporal order)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10, framealpha=0.95)
    ax.grid(alpha=0.3)

    # annotate the gap (real - shuffled) at each phase count where both exist
    for xi, (v_u, v_s) in enumerate(zip(unshuffled, shuffled)):
        if v_u is not None and v_s is not None:
            gap = v_u - v_s
            y_mid = (v_u + v_s) / 2
            ax.annotate(f"+{gap:.3f}", xy=(xi, y_mid), xytext=(8, 0),
                        textcoords="offset points", fontsize=8, color="gray")

    plt.tight_layout()
    plt.savefig(SAVE_PATH, dpi=150)
    print(f"\nSaved: {SAVE_PATH}")
    plt.close(fig)
    plt.show()


if __name__ == "__main__":
    print("Loading results...")
    x_labels, unshuffled, shuffled = collect_series()

    print("\nSummary:")
    for lbl, u, s in zip(x_labels, unshuffled, shuffled):
        u_str = f"{u:.4f}" if u is not None else "MISSING"
        s_str = f"{s:.4f}" if s is not None else ("n/a" if lbl == "1" else "MISSING")
        print(f"  phases={lbl:>5}  real={u_str:>10}  shuffled={s_str:>10}")

    plot_comparison(x_labels, unshuffled, shuffled)