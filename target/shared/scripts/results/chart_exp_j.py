# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Experiment J charts in the quals scaling-notebook style."""

import argparse
import csv
import json
import logging
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

logger = logging.getLogger("chart_exp_j")

FONT_SIZE = 12
TITLE_SIZE = 14
LEGEND_SIZE = 10
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.grid": False,
})
BAR_EDGE = "black"
BAR_LW = 0.8

METHOD_LABELS = {
    "contexttable": "Cylon ContextTable",
    "faiss_flat_ip": "FAISS IndexFlatIP (exact)",
    "faiss_hnsw": "FAISS HNSW (approximate)",
}
METHOD_COLORS = {"contexttable": "#1f77b4", "faiss_flat_ip": "#ff7f0e", "faiss_hnsw": "#2ca02c"}
DIM_COLORS = {256: "#2ca02c", 512: "#1f77b4", 1024: "#d62728"}
SYNTHETIC = "synthetic_clustered"


def _save(fig, output_dir, name, chart_format, chart_dpi):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{name}.{chart_format}")
    fig.savefig(path, dpi=chart_dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("wrote %s", path)
    return path


def _legend_below(ax, ncol=2):
    ax.legend(fontsize=LEGEND_SIZE, ncol=ncol, loc="lower center",
              bbox_to_anchor=(0.5, -0.32), frameon=True)


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _synthetic(rows, **match):
    return [r for r in rows if r["source"] == SYNTHETIC
            and all(int(r[k]) == v if k in ("dim", "n_stored") else r[k] == v
                    for k, v in match.items())]


def chart_latency_vs_n(latency_summary, dim, output_dir, chart_format, chart_dpi):
    fig, ax = plt.subplots(figsize=(10, 6))
    plotted = False
    for method, label in METHOD_LABELS.items():
        rows = sorted(_synthetic(latency_summary, dim=dim, method=method),
                      key=lambda r: int(r["n_stored"]))
        if not rows:
            continue
        ax.errorbar([int(r["n_stored"]) for r in rows],
                    [_num(r["mean_us"]) / 1000.0 for r in rows],
                    yerr=[_num(r["mean_us_std"]) / 1000.0 for r in rows],
                    marker="o", lw=2, capsize=5, color=METHOD_COLORS[method], label=label)
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xlabel("Stored embeddings N (log scale)", fontsize=FONT_SIZE)
    ax.set_ylabel("Mean per-query search latency (ms, log scale)", fontsize=FONT_SIZE)
    ax.set_title(f"Search latency vs stored embeddings, D = {dim}", fontsize=TITLE_SIZE)
    _legend_below(ax, ncol=3)
    return _save(fig, output_dir, f"expj_latency_vs_n_d{dim}", chart_format, chart_dpi)


def chart_scan_throughput(latency_summary, output_dir, chart_format, chart_dpi):
    fig, ax = plt.subplots(figsize=(10, 6))
    plotted = False
    dims = sorted({int(r["dim"]) for r in latency_summary if r["source"] == SYNTHETIC})
    for dim in dims:
        rows = sorted(_synthetic(latency_summary, dim=dim, method="contexttable"),
                      key=lambda r: int(r["n_stored"]))
        if not rows:
            continue
        ax.errorbar([int(r["n_stored"]) for r in rows],
                    [_num(r["scan_gb_per_s"]) for r in rows],
                    yerr=[_num(r["scan_gb_per_s_std"]) for r in rows],
                    marker="o", lw=2, capsize=5, color=DIM_COLORS.get(dim, "#333333"),
                    label=f"ContextTable D = {dim}")
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xlabel("Stored embeddings N (log scale)", fontsize=FONT_SIZE)
    ax.set_ylabel("Embedding bytes scanned per second (GB/s)", fontsize=FONT_SIZE)
    ax.set_title("ContextTable cosine scan throughput vs stored embeddings", fontsize=TITLE_SIZE)
    _legend_below(ax, ncol=3)
    return _save(fig, output_dir, "expj_scan_throughput_vs_n", chart_format, chart_dpi)


def chart_recall_bars(recall_rows, n_stored, output_dir, chart_format, chart_dpi):
    dims = sorted({int(r["dim"]) for r in _synthetic(recall_rows, n_stored=n_stored)})
    if not dims:
        return None
    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.8 / len(METHOD_LABELS)
    positions = np.arange(len(dims))
    for offset, (method, label) in enumerate(METHOD_LABELS.items()):
        heights = []
        for dim in dims:
            match = _synthetic(recall_rows, dim=dim, n_stored=n_stored, method=method)
            heights.append(_num(match[0]["recall_at_k"]) if match else 0.0)
        ax.bar(positions + (offset - 1) * width, heights, width, color=METHOD_COLORS[method],
               edgecolor=BAR_EDGE, linewidth=BAR_LW, label=label)
    top_k = int(recall_rows[0]["top_k"])
    ax.set_xticks(positions)
    ax.set_xticklabels([f"D = {d}" for d in dims])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel(f"Recall@{top_k} against exact search", fontsize=FONT_SIZE)
    ax.set_title(f"Recall@{top_k} at N = {n_stored:,} stored embeddings", fontsize=TITLE_SIZE)
    _legend_below(ax, ncol=3)
    return _save(fig, output_dir, f"expj_recall_at_k_n{n_stored}", chart_format, chart_dpi)


def chart_hit_rate_vs_threshold(hit_summary, output_dir, chart_format, chart_dpi):
    if not hit_summary:
        return None
    rows = sorted(hit_summary, key=lambda r: _num(r["threshold"]))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar([_num(r["threshold"]) for r in rows], [_num(r["hit_rate"]) for r in rows],
                yerr=[_num(r["hit_rate_std"]) for r in rows], marker="o", lw=2, capsize=5,
                color="#1f77b4", label=f"Titan V2 astronomy prompts, D = {int(rows[0]['dim'])}")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Similarity threshold", fontsize=FONT_SIZE)
    ax.set_ylabel("Semantic hit rate h (similarity only)", fontsize=FONT_SIZE)
    ax.set_title("Semantic hit rate vs similarity threshold", fontsize=TITLE_SIZE)
    _legend_below(ax, ncol=1)
    return _save(fig, output_dir, "expj_hit_rate_vs_threshold", chart_format, chart_dpi)


def render_all(latency_summary, recall_rows, hit_summary, output_dir, chart_format="png",
               chart_dpi=150, recall_n_stored=10000):
    paths = []
    dims = sorted({int(r["dim"]) for r in latency_summary if r["source"] == SYNTHETIC})
    for dim in dims:
        paths.append(chart_latency_vs_n(latency_summary, dim, output_dir, chart_format, chart_dpi))
    paths.append(chart_scan_throughput(latency_summary, output_dir, chart_format, chart_dpi))
    paths.append(chart_recall_bars(recall_rows, recall_n_stored, output_dir, chart_format,
                                   chart_dpi))
    paths.append(chart_hit_rate_vs_threshold(hit_summary, output_dir, chart_format, chart_dpi))
    return [p for p in paths if p]


def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as handle:
        return list(csv.DictReader(handle))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--chart-format", default="png")
    parser.add_argument("--chart-dpi", type=int, default=150)
    parser.add_argument("--recall-n-stored", type=int, default=10000)
    args = parser.parse_args(argv)
    paths = render_all(_read_csv(os.path.join(args.input_dir, "latency_summary.csv")),
                       _read_csv(os.path.join(args.input_dir, "recall.csv")),
                       _read_csv(os.path.join(args.input_dir, "hit_rate_summary.csv")),
                       args.output_dir, args.chart_format, args.chart_dpi, args.recall_n_stored)
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
