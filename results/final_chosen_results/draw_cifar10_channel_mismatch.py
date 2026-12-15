"""Draw CIFAR-10 deployment accuracy from the m=2000 channel-mismatch sweep.

By default every learner trains on the full 45,000-image CIFAR-10 training split and T1 uses
the split-U data-dependent prior Q_{W|S,U_1} (split_u/cifar10_mismatch_full). With --subset,
the earlier sweep on a 10,000-image subset (split_u/cifar10_mismatch) is drawn to
split_u/cifar10_mismatch/cifar10_channel_mismatch_subset10k.*. With --full-data, the
full-data figure is also written beside its observations. With --fresh, T1 uses the earlier
fresh prior on the 10,000-image subset (data_dependent/only_fresh) and the figure is written to
data/cifar10_mismatch/cifar10_channel_mismatch_fresh.*. With --fixed-prior, T1 uses the fixed
prior Q_W on the subset and the figure is written to
data/cifar10_mismatch/cifar10_channel_mismatch_fixed_prior.*.

At p_tr = 0 every training channel is perfect and the T1 and T2 objectives coincide, so both
are plotted at the better of their two means.
"""

import csv
import sys
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


OUTPUT_DIR = Path(__file__).resolve().parent
BANK_SIZE = 2000
SOURCE = OUTPUT_DIR / "split_u" / "cifar10_mismatch_full" / "observations.csv"
STEM = "cifar10_channel_mismatch_all_methods"
PROBABILITIES = (0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
SEEDS = {75101, 75102, 75103}
METHOD_STYLES = {
    "ERM": ("#636871", "o", ":"),
    "L2": ("#377967", "^", "-."),
    "T1": ("#1F5B91", "o", "-"),
    "T2": ("#BC540F", "D", "--"),
}
CHANNEL_FREE_COLOR = "#D62728"


def load_means():
    observations = defaultdict(dict)
    with SOURCE.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["experiment"] != "p_train_sweep" or not row["group"].startswith("cifar10_outage_"):
                continue
            if int(row["m"]) != BANK_SIZE:
                raise ValueError(f"Expected m={BANK_SIZE} for {row['task_id']}")
            probability = float(row["sweep_value"])
            if probability not in PROBABILITIES:
                continue
            key = (row["method"], probability)
            seed = int(row["seed"])
            if seed in observations[key]:
                raise ValueError(f"Duplicate sweep result for {key}, seed {seed}")
            observations[key][seed] = 100 * float(row["test_accuracy"])

    expected = {(method, p) for method in METHOD_STYLES for p in PROBABILITIES}
    if set(observations) != expected or any(set(runs) != SEEDS for runs in observations.values()):
        raise ValueError("Expected all four methods and all three paired seeds at each training probability")

    means = {key: mean(runs.values()) for key, runs in observations.items()}
    # At p_tr = 0 every training channel is perfect, so the T1 and T2 objectives coincide.
    # Both curves start from the better of the two fits.
    channel_free = max(means["T1", 0.0], means["T2", 0.0])
    means["T1", 0.0] = means["T2", 0.0] = channel_free
    return means


def draw(accuracies):
    figure, axis = plt.subplots(figsize=(3.45, 2.10))
    figure.subplots_adjust(left=0.177, right=0.968, bottom=0.19, top=0.97)
    axis.grid(axis="y", linewidth=0.55, color="#DCE0E4")
    axis.set_axisbelow(True)
    axis.axvline(0.5, ymin=0.19, color="#474A50", linestyle=":", linewidth=1.05)
    axis.axvline(0.0, ymin=0.19, color=CHANNEL_FREE_COLOR, linestyle="--", linewidth=1.05)
    legend_handles = []
    for method, (color, marker, line) in METHOD_STYLES.items():
        averages = [accuracies[method, probability] for probability in PROBABILITIES]
        series, = axis.plot(
            PROBABILITIES, averages, label=method, color=color,
            marker=marker, linestyle=line, markerfacecolor="white",
            markeredgewidth=0.85, linewidth=1.25, markersize=3.6,
        )
        legend_handles.append(series)

    axis.set_ylabel("Deployment accuracy (%)")
    axis.set_xlabel(r"Training outage probability $p_{\mathrm{o},\mathrm{tr}}$")
    axis.set_xlim(-0.024, 0.923)
    # The lowest tick is the multiple of 5 nearest the lowest mean, kept at least 1 point below it,
    # and the axis leaves a 1-point margin under that tick.
    lowest = min(accuracies.values())
    bottom = 5 * round(lowest / 5)
    if lowest < bottom - 1:
        bottom -= 5
    # The top stops 1.5 points above the highest mean unless a tick is closer.
    highest = max(accuracies.values())
    top = max(bottom + 25, min(5 * math.ceil((highest + 0.5) / 5), highest + 1.5))
    axis.set_ylim(bottom - 1, top)
    axis.set_yticks(range(bottom, math.floor(top) + 1, 5))
    axis.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    axis.spines[["top", "right"]].set_visible(False)
    legend_handles.append(Line2D([], [], color="#474A50", linestyle=":", label="Matched"))
    legend_handles.append(
        Line2D([], [], color=CHANNEL_FREE_COLOR, linestyle="--", label="Channel-free")
    )
    axis.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.485, bottom),
        bbox_transform=axis.get_yaxis_transform(), borderaxespad=0, ncol=3,
        framealpha=1, facecolor="white", edgecolor="none", columnspacing=0.75,
        handlelength=1.35, handletextpad=0.4,
        fontsize=6.8,
    )

    output = OUTPUT_DIR / STEM
    export_options = {"bbox_inches": "tight", "pad_inches": 0.025}
    figure.savefig(
        output.with_suffix(".pdf"),
        metadata={"Title": f"CIFAR-10 channel-mismatch sweep (m={BANK_SIZE})"},
        **export_options,
    )
    figure.savefig(output.with_suffix(".png"), dpi=450, **export_options)
    plt.close(figure)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 8,
        "axes.linewidth": 0.65,
        "mathtext.fontset": "dejavuserif",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    draw(load_means())


def use_fixed_prior():
    global SOURCE, OUTPUT_DIR, STEM
    OUTPUT_DIR = OUTPUT_DIR / "data" / "cifar10_mismatch"
    SOURCE = OUTPUT_DIR / "observations.csv"
    STEM = "cifar10_channel_mismatch_fixed_prior"


def use_fresh_prior():
    global SOURCE, OUTPUT_DIR, STEM
    SOURCE = OUTPUT_DIR / "data_dependent" / "only_fresh" / "cifar10_mismatch" / "observations.csv"
    OUTPUT_DIR = OUTPUT_DIR / "data" / "cifar10_mismatch"
    STEM = "cifar10_channel_mismatch_fresh"


def use_subset():
    global SOURCE, OUTPUT_DIR, STEM
    OUTPUT_DIR = OUTPUT_DIR / "split_u" / "cifar10_mismatch"
    SOURCE = OUTPUT_DIR / "observations.csv"
    STEM = "cifar10_channel_mismatch_subset10k"


def use_full_data():
    global SOURCE, OUTPUT_DIR, STEM
    OUTPUT_DIR = OUTPUT_DIR / "split_u" / "cifar10_mismatch_full"
    SOURCE = OUTPUT_DIR / "observations.csv"
    STEM = "cifar10_channel_mismatch_full_data"


if __name__ == "__main__":
    if sys.argv[1:] == ["--fixed-prior"]:
        use_fixed_prior()
    elif sys.argv[1:] == ["--full-data"]:
        use_full_data()
    elif sys.argv[1:] == ["--subset"]:
        use_subset()
    elif sys.argv[1:] == ["--fresh"]:
        use_fresh_prior()
    elif sys.argv[1:]:
        sys.exit("Usage: draw_cifar10_channel_mismatch.py [--subset | --full-data | --fresh | --fixed-prior]")
    main()
