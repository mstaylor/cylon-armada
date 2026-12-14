"""Charts of classic Cosmic AI on Vista GPU, Vista CPU and AWS Lambda by data size.

Reads gpu_vs_cpu_summary.csv (one row per series and data size) and draws the like-for-like rows
of one series, so every point compares the same world size and partitions. The Lambda values are
the published large-scale runs (AI-for-Astronomy aws/results/large_scale, 100 MB partitions).
Charts: bars (end to end time), time (lines with sample std error bars) and throughput (GB/s).
"""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PLATFORMS = (
    ("gpu", "Vista GPU ({gpu_nodes} GH200 nodes, {world_size} workers)", "#2a78d6"),
    ("cpu", "Vista CPU ({cpu_nodes} Grace nodes, {world_size} workers)", "#eb6834"),
    ("lambda", "AWS Lambda", "#1baf7a"),
)


def mean_std(row, platform):
    return float(row[f"{platform}_e2e_s_mean"]), float(row[f"{platform}_e2e_s_std"] or 0.0)


def throughput(row):
    data_gb = float(row["data_gb"])
    out = {}
    for platform, _, _ in PLATFORMS:
        mean, std = mean_std(row, platform)
        out[platform] = (data_gb / mean, data_gb * std / mean ** 2)
    return out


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


def finish(fig, ax, title, ylabel, context, output_path, dpi):
    ax.set_xlabel("Data size")
    ax.set_ylabel(ylabel)
    ax.set_title(title.format(**context), weight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def draw_bars(rows, title, output_path, dpi, context):
    positions = np.arange(len(rows))
    width = 0.8 / len(PLATFORMS)
    fig, ax = plt.subplots(figsize=(10, 6), facecolor="white")
    for index, (platform, label, color) in enumerate(PLATFORMS):
        ax.bar(positions + (index - (len(PLATFORMS) - 1) / 2) * width, [mean_std(row, platform)[0] for row in rows],
               width, color=color, edgecolor="black", linewidth=0.8, label=label.format(**context))
    ax.set_xticks(positions, [size_label(row["data_gb"]) for row in rows])
    finish(fig, ax, title, "End to end time (s)", context, output_path, dpi)


def draw_lines(rows, title, output_path, dpi, context, values, ylabel):
    sizes = [float(row["data_gb"]) for row in rows]
    fig, ax = plt.subplots(figsize=(10, 6), facecolor="white")
    for platform, label, color in PLATFORMS:
        points = [values(row)[platform] for row in rows]
        ax.errorbar(sizes, [m for m, _ in points], yerr=[s for _, s in points], marker="o", color=color,
                    ecolor=color, lw=2, capsize=5, label=label.format(**context))
    ax.set_xticks(sizes, [size_label(row["data_gb"]) for row in rows])
    ax.set_ylim(bottom=0)
    ax.minorticks_off()
    finish(fig, ax, title, ylabel, context, output_path, dpi)


def draw_time(rows, title, output_path, dpi, context):
    draw_lines(rows, title, output_path, dpi, context,
               lambda row: {platform: mean_std(row, platform) for platform, _, _ in PLATFORMS}, "End to end time (s)")


def draw_throughput(rows, title, output_path, dpi, context):
    draw_lines(rows, title, output_path, dpi, context, throughput, "Throughput (GB/s)")


CHARTS = {"bars": draw_bars, "time": draw_time, "throughput": draw_throughput}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--series", required=True)
    parser.add_argument("--chart", choices=sorted(CHARTS), required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--dpi", type=int, required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rows = load_rows(args.summary, args.series)
    CHARTS[args.chart](rows, args.title, args.output, args.dpi, rows[0])


if __name__ == "__main__":
    main()