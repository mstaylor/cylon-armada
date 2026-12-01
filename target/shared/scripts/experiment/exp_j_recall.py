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

"""Experiment J local benchmark: ContextTable recall and search latency against FAISS.

Measures recall@k and nearest-neighbour cosine recall of the Cylon ContextTable
against a FAISS exact baseline (IndexFlatIP on normalized vectors) and an HNSW
approximate index, per-query search latency of all three across stored-embedding
counts and dimensions, and the similarity-only semantic hit rate h over the real
Titan embeddings already on disk. No AWS calls are made.
"""

import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time

import numpy as np

_SCRIPTS = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

_DEFAULT_REAL_EMBEDDINGS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "results", "armc_phase1_tolerance", "dataset", "embeddings.npy")
_DEFAULT_OUTPUT_DIR = os.path.expanduser("~/cylon_experiments/cylon-armada/local/expj")
_DEFAULT_CHART_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "results", "exp_j", "charts")

METHOD_CONTEXT_TABLE = "contexttable"
METHOD_FAISS_FLAT = "faiss_flat_ip"
METHOD_FAISS_HNSW = "faiss_hnsw"
METHODS = (METHOD_CONTEXT_TABLE, METHOD_FAISS_FLAT, METHOD_FAISS_HNSW)


def normalize_rows(matrix):
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def noise_scale_for_intra_cosine(dim, intra_cosine):
    if not 0.0 < intra_cosine < 1.0:
        raise ValueError(f"intra_cosine must lie in (0, 1), got {intra_cosine}")
    return float(np.sqrt((1.0 / intra_cosine - 1.0) / dim))


def clustered_embeddings(n_rows, dim, cluster_size, intra_cosine, rng):
    n_clusters = max(1, int(np.ceil(n_rows / cluster_size)))
    centers = normalize_rows(rng.standard_normal((n_clusters, dim), dtype=np.float32))
    assignment = rng.integers(0, n_clusters, size=n_rows)
    sigma = noise_scale_for_intra_cosine(dim, intra_cosine)
    noise = rng.standard_normal((n_rows, dim), dtype=np.float32) * sigma
    return normalize_rows(centers[assignment] + noise)


def uniform_sphere_embeddings(n_rows, dim, rng):
    return normalize_rows(rng.standard_normal((n_rows, dim), dtype=np.float32))


def recall_at_k(retrieved_ids, exact_ids, k):
    retrieved_ids = np.asarray(retrieved_ids)
    exact_ids = np.asarray(exact_ids)
    if exact_ids.shape[0] == 0:
        return 0.0
    hits = 0
    for retrieved_row, exact_row in zip(retrieved_ids, exact_ids):
        truth = {int(i) for i in exact_row[:k] if i >= 0}
        found = {int(i) for i in retrieved_row[:k] if i >= 0}
        hits += len(truth & found) / max(1, len(truth))
    return hits / exact_ids.shape[0]


def nearest_neighbor_cosine_recall(returned_top1, exact_top1, stored, min_cosine):
    returned_top1 = np.asarray(returned_top1)
    exact_top1 = np.asarray(exact_top1)
    if exact_top1.shape[0] == 0:
        return 0.0
    valid = returned_top1 >= 0
    agreement = np.zeros(exact_top1.shape[0], dtype=bool)
    if valid.any():
        cosines = np.einsum("ij,ij->i", stored[returned_top1[valid]], stored[exact_top1[valid]])
        agreement[valid] = cosines >= min_cosine
    return float(agreement.mean())


def sequential_hit_rate(embeddings, threshold, table):
    hits = 0
    for row_index, embedding in enumerate(embeddings):
        found = table.search(embedding, threshold=threshold, top_k=1)
        if found:
            hits += 1
        else:
            table.put(f"ctx-{row_index}", embedding=embedding)
    return hits / embeddings.shape[0] if embeddings.shape[0] else 0.0


def mean_and_sample_std(values):
    values = [float(v) for v in values]
    if not values:
        return float("nan"), float("nan")
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) >= 2 else 0.0
    return mean, std


class ContextTableSearcher:
    def __init__(self, stored, context_table_cls):
        self.name = METHOD_CONTEXT_TABLE
        self._table = context_table_cls(stored.shape[1])
        start = time.perf_counter()
        for row_index, embedding in enumerate(stored):
            self._table.put(f"ctx-{row_index}", embedding=embedding)
        self._table.search(stored[0], threshold=-1.0, top_k=1)
        self.build_seconds = time.perf_counter() - start

    def search(self, query, k):
        found = self._table.search(query, threshold=-1.0, top_k=k)
        ids = np.full(k, -1, dtype=np.int64)
        sims = np.full(k, -np.inf, dtype=np.float32)
        for slot, item in enumerate(found[:k]):
            ids[slot] = item["index"]
            sims[slot] = item["similarity"]
        return ids, sims


class FaissSearcher:
    def __init__(self, name, index, stored):
        self.name = name
        self._index = index
        start = time.perf_counter()
        self._index.add(stored)
        self.build_seconds = time.perf_counter() - start

    def search(self, query, k):
        sims, ids = self._index.search(query.reshape(1, -1), k)
        return ids[0], sims[0]


def build_searchers(stored, args, faiss_module, context_table_cls):
    dim = stored.shape[1]
    hnsw = faiss_module.IndexHNSWFlat(dim, args.hnsw_m, faiss_module.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = args.hnsw_ef_construction
    hnsw.hnsw.efSearch = args.hnsw_ef_search
    return [
        ContextTableSearcher(stored, context_table_cls),
        FaissSearcher(METHOD_FAISS_FLAT, faiss_module.IndexFlatIP(dim), stored),
        FaissSearcher(METHOD_FAISS_HNSW, hnsw, stored),
    ]


def search_all(searcher, queries, k):
    ids = np.empty((queries.shape[0], k), dtype=np.int64)
    sims = np.empty((queries.shape[0], k), dtype=np.float32)
    for row, query in enumerate(queries):
        ids[row], sims[row] = searcher.search(query, k)
    return ids, sims


def time_queries(searcher, queries, k):
    latencies_us = np.empty(queries.shape[0], dtype=np.float64)
    for row, query in enumerate(queries):
        start = time.perf_counter_ns()
        searcher.search(query, k)
        latencies_us[row] = (time.perf_counter_ns() - start) / 1000.0
    return latencies_us


def evaluate_configuration(source, stored, queries, args, faiss_module, context_table_cls):
    n_stored, dim = stored.shape
    searchers = build_searchers(stored, args, faiss_module, context_table_cls)
    exact = next(s for s in searchers if s.name == METHOD_FAISS_FLAT)
    exact_ids, exact_sims = search_all(exact, queries, args.top_k)
    query_hits = exact_sims[:, 0] >= args.threshold

    recall_rows = []
    for searcher in searchers:
        ids, _ = search_all(searcher, queries, args.top_k)
        recall_rows.append({
            "source": source, "dim": dim, "n_stored": n_stored, "method": searcher.name,
            "n_queries": queries.shape[0], "top_k": args.top_k,
            "recall_at_1": recall_at_k(ids, exact_ids, 1),
            "recall_at_k": recall_at_k(ids, exact_ids, args.top_k),
            "nn_cosine_recall": nearest_neighbor_cosine_recall(
                ids[:, 0], exact_ids[:, 0], stored, args.recall_min_cosine),
            "recall_min_cosine": args.recall_min_cosine,
            "query_hit_fraction": float(query_hits.mean()),
            "threshold": args.threshold,
            "build_seconds": searcher.build_seconds,
        })

    latency_queries = queries[:args.latency_queries]
    latency_hits = query_hits[:args.latency_queries]
    for searcher in searchers:
        time_queries(searcher, queries[:args.warmup_queries], args.top_k)

    latency_rows = []
    for run in range(1, args.runs + 1):
        for searcher in searchers:
            latencies = time_queries(searcher, latency_queries, args.top_k)
            latency_rows.append({
                "source": source, "dim": dim, "n_stored": n_stored, "method": searcher.name,
                "run": run, "n_queries": latency_queries.shape[0], "top_k": args.top_k,
                "mean_us": float(latencies.mean()),
                "p50_us": float(np.percentile(latencies, 50)),
                "p95_us": float(np.percentile(latencies, 95)),
                "hit_mean_us": float(latencies[latency_hits].mean()) if latency_hits.any() else "",
                "miss_mean_us": float(latencies[~latency_hits].mean()) if (~latency_hits).any() else "",
                "n_hit_queries": int(latency_hits.sum()),
                "scan_gb_per_s": n_stored * dim * 4 / (float(latencies.mean()) * 1e-6) / 1e9,
            })
    return recall_rows, latency_rows


def synthetic_configuration(n_stored, dim, args, rng):
    n_queries = args.queries
    n_miss = int(round(n_queries * args.miss_query_fraction))
    clustered = clustered_embeddings(n_stored + n_queries - n_miss, dim,
                                     args.synthetic_cluster_size,
                                     args.synthetic_intra_cosine, rng)
    clustered = clustered[rng.permutation(clustered.shape[0])]
    stored = clustered[:n_stored]
    queries = np.vstack([clustered[n_stored:], uniform_sphere_embeddings(n_miss, dim, rng)])
    return stored, np.ascontiguousarray(queries[rng.permutation(n_queries)])


def real_configuration(real, args, rng):
    order = rng.permutation(real.shape[0])
    n_queries = min(args.real_holdout, real.shape[0] - 1)
    stored = np.ascontiguousarray(real[order[n_queries:]])
    return stored, np.ascontiguousarray(real[order[:n_queries]])


def hit_rate_records(real, args, context_table_cls):
    rows = []
    for ordering in range(args.hit_rate_orderings):
        rng = np.random.default_rng(args.seed + 1000 + ordering)
        permuted = np.ascontiguousarray(real[rng.permutation(real.shape[0])])
        for threshold in args.hit_rate_thresholds:
            table = context_table_cls(real.shape[1])
            rows.append({
                "source": "titan_v2_astronomy", "dim": real.shape[1], "n_items": real.shape[0],
                "ordering": ordering, "threshold": threshold,
                "hit_rate": sequential_hit_rate(permuted, threshold, table),
                "stored_after": table.size,
            })
    return rows


def summarize_latency(latency_rows):
    groups = {}
    for row in latency_rows:
        key = (row["source"], row["dim"], row["n_stored"], row["method"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (source, dim, n_stored, method), rows in sorted(groups.items()):
        out = {"source": source, "dim": dim, "n_stored": n_stored, "method": method,
               "runs": len(rows)}
        for metric in ("mean_us", "p50_us", "p95_us", "scan_gb_per_s", "hit_mean_us", "miss_mean_us"):
            values = [r[metric] for r in rows if r[metric] != ""]
            out[metric], out[f"{metric}_std"] = mean_and_sample_std(values) if values else ("", "")
        summary.append(out)
    return summary


def summarize_hit_rate(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["source"], row["dim"], row["threshold"]), []).append(row)
    summary = []
    for (source, dim, threshold), items in sorted(groups.items()):
        h_mean, h_std = mean_and_sample_std([r["hit_rate"] for r in items])
        s_mean, s_std = mean_and_sample_std([r["stored_after"] for r in items])
        summary.append({"source": source, "dim": dim, "threshold": threshold,
                        "orderings": len(items), "hit_rate": h_mean, "hit_rate_std": h_std,
                        "stored_after": s_mean, "stored_after_std": s_std})
    return summary


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = list(rows[0].keys())
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def environment_record(args, faiss_module):
    import pyarrow
    return {
        "argv": sys.argv, "args": vars(args), "seed": args.seed,
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "cpu_count": os.cpu_count(), "numpy": np.__version__, "pyarrow": pyarrow.__version__,
        "faiss": faiss_module.__version__, "faiss_threads": args.faiss_threads,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def parse_args(argv=None):
    env = os.environ.get
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dims", type=int, nargs="+",
                        default=[int(d) for d in env("EXPJ_DIMS", "256 512 1024").split()])
    parser.add_argument("--sizes", type=int, nargs="+",
                        default=[int(n) for n in env(
                            "EXPJ_SIZES", "100 1000 2500 5000 10000 25000 50000").split()])
    parser.add_argument("--queries", type=int, default=int(env("EXPJ_QUERIES", "1000")))
    parser.add_argument("--latency-queries", type=int,
                        default=int(env("EXPJ_LATENCY_QUERIES", "100")))
    parser.add_argument("--warmup-queries", type=int,
                        default=int(env("EXPJ_WARMUP_QUERIES", "50")))
    parser.add_argument("--runs", type=int, default=int(env("EXPJ_RUNS", "4")))
    parser.add_argument("--top-k", type=int, default=int(env("EXPJ_TOP_K", "10")))
    parser.add_argument("--threshold", type=float,
                        default=float(env("SIMILARITY_THRESHOLD", "0.85")))
    parser.add_argument("--recall-min-cosine", type=float,
                        default=float(env("EXPJ_RECALL_MIN_COSINE", "0.95")))
    parser.add_argument("--miss-query-fraction", type=float,
                        default=float(env("EXPJ_MISS_QUERY_FRACTION", "0.25")))
    parser.add_argument("--synthetic-cluster-size", type=int,
                        default=int(env("EXPJ_SYNTHETIC_CLUSTER_SIZE", "10")))
    parser.add_argument("--synthetic-intra-cosine", type=float,
                        default=float(env("EXPJ_SYNTHETIC_INTRA_COSINE", "0.85")))
    parser.add_argument("--hnsw-m", type=int, default=int(env("EXPJ_HNSW_M", "32")))
    parser.add_argument("--hnsw-ef-construction", type=int,
                        default=int(env("EXPJ_HNSW_EF_CONSTRUCTION", "40")))
    parser.add_argument("--hnsw-ef-search", type=int,
                        default=int(env("EXPJ_HNSW_EF_SEARCH", "64")))
    parser.add_argument("--faiss-threads", type=int, default=int(env("EXPJ_FAISS_THREADS", "1")))
    parser.add_argument("--real-embeddings", default=env("EXPJ_REAL_EMBEDDINGS",
                                                         _DEFAULT_REAL_EMBEDDINGS))
    parser.add_argument("--real-holdout", type=int, default=int(env("EXPJ_REAL_HOLDOUT", "253")))
    parser.add_argument("--hit-rate-thresholds", type=float, nargs="+",
                        default=[float(t) for t in env(
                            "EXPJ_HIT_RATE_THRESHOLDS", "0.70 0.80 0.85 0.90 0.95").split()])
    parser.add_argument("--hit-rate-orderings", type=int,
                        default=int(env("EXPJ_HIT_RATE_ORDERINGS", "4")))
    parser.add_argument("--seed", type=int, default=int(env("EXPJ_SEED", "20261116")))
    parser.add_argument("--output-dir", default=env("EXPJ_OUTPUT_DIR", _DEFAULT_OUTPUT_DIR))
    parser.add_argument("--chart-dir", default=env("EXPJ_CHART_DIR", _DEFAULT_CHART_DIR))
    parser.add_argument("--chart-format", default=env("EXPJ_CHART_FORMAT", "png"))
    parser.add_argument("--chart-dpi", type=int, default=int(env("EXPJ_CHART_DPI", "150")))
    parser.add_argument("--skip-charts", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import faiss
    from cylon_armada.context_table import ContextTable

    faiss.omp_set_num_threads(args.faiss_threads)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "environment.json"), "w") as handle:
        json.dump(environment_record(args, faiss), handle, indent=2)

    recall_rows, latency_rows = [], []
    real = None
    if args.real_embeddings and os.path.exists(args.real_embeddings):
        real = normalize_rows(np.load(args.real_embeddings))
        stored, queries = real_configuration(real, args, np.random.default_rng(args.seed))
        r_rows, l_rows = evaluate_configuration("titan_v2_astronomy", stored, queries,
                                                args, faiss, ContextTable)
        recall_rows += r_rows
        latency_rows += l_rows
        print(f"real dim={real.shape[1]} n_stored={stored.shape[0]} done", flush=True)

    for dim in args.dims:
        for n_stored in args.sizes:
            rng = np.random.default_rng([args.seed, dim, n_stored])
            stored, queries = synthetic_configuration(n_stored, dim, args, rng)
            r_rows, l_rows = evaluate_configuration("synthetic_clustered", stored, queries,
                                                    args, faiss, ContextTable)
            recall_rows += r_rows
            latency_rows += l_rows
            ct = next(r for r in l_rows if r["method"] == METHOD_CONTEXT_TABLE)
            print(f"synthetic dim={dim} n_stored={n_stored} contexttable_mean_us={ct['mean_us']:.1f}",
                  flush=True)
            write_csv(os.path.join(args.output_dir, "latency_records.csv"), latency_rows)
            write_csv(os.path.join(args.output_dir, "recall.csv"), recall_rows)

    hit_rows = hit_rate_records(real, args, ContextTable) if real is not None else []
    latency_summary = summarize_latency(latency_rows)
    hit_summary = summarize_hit_rate(hit_rows)

    write_csv(os.path.join(args.output_dir, "latency_records.csv"), latency_rows)
    write_csv(os.path.join(args.output_dir, "latency_summary.csv"), latency_summary)
    write_csv(os.path.join(args.output_dir, "recall.csv"), recall_rows)
    write_csv(os.path.join(args.output_dir, "hit_rate_records.csv"), hit_rows)
    write_csv(os.path.join(args.output_dir, "hit_rate_summary.csv"), hit_summary)
    with open(os.path.join(args.output_dir, "summary.json"), "w") as handle:
        json.dump({"latency": latency_summary, "recall": recall_rows, "hit_rate": hit_summary},
                  handle, indent=2)

    if not args.skip_charts:
        from results import chart_exp_j
        chart_exp_j.render_all(latency_summary, recall_rows, hit_summary, args.chart_dir,
                               args.chart_format, args.chart_dpi)
    return 0


if __name__ == "__main__":
    sys.exit(main())
