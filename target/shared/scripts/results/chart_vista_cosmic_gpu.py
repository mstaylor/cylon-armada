"""Bar chart of classic Cosmic AI end to end time on Vista GPU, Vista CPU and AWS Lambda by data size.

Reads gpu_vs_cpu_summary.csv (one row per series and data size) and draws the like-for-like rows
of one series, so every bar group compares the same world size and partitions.
"""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PLATFORMS = (
    ("gpu_e2e_s_mean", "Vista GPU ({gpu_nodes} GH200 nodes, {world_size} workers)", "#2a78d6"),
    ("cpu_e2e_s_mean", "Vista CPU ({cpu_nodes} Grace nodes, {world_size} workers)", "#eb6834"),
    ("lambda_e2e_s_mean", "AWS Lambda", "#1baf7a"),
)


def load_rows(summary_path, series):
    with open(summary_path) as f:
        rows = [row for row in csv.DictReader(f)
                if row["series"] == series and row["like_for_like"] == "True"]
    if not rows:
        raise ValueError(f"no like for like rows for series {series} in {summary_path}")
    return sorted(rows, key=lambda row: float(row["data_gb"]))


def size_label(data_gb):
    gb = float(data_gb)
    return "1 TB" if gb == 1000 else f"{gb:g} GB"


def draw(rows, title, output_path, dpi):
    positions = np.arange(len(rows))
    width = 0.8 / len(PLATFORMS)
    fig, ax = plt.subplots(figsize=(10, 6), facecolor="white")
    for index, (column, label, color) in enumerate(PLATFORMS):
        ax.bar(positions + (index - (len(PLATFORMS) - 1) / 2) * width, [float(row[column]) for row in rows],
               width, color=color, edgecolor="black", linewidth=0.8, label=label.format(**rows[0]))
    ax.set_xticks(positions, [size_label(row["data_gb"]) for row in rows])
    ax.set_xlabel("Data size")
    ax.set_ylabel("End to end time (s)")
    ax.set_title(title.format(**rows[0]), weight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--series", default="ws768")
    parser.add_argument("--title", default="Cosmic AI Inference Time by Data Size")
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    draw(load_rows(args.summary, args.series), args.title, args.output, args.dpi)


if __name__ == "__main__":
    main()