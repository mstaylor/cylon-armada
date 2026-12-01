import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.container import BarContainer  # noqa: E402

from results import chart_exp_j  # noqa: E402


def _recall_row(dim, method, recall):
    return {"source": chart_exp_j.SYNTHETIC, "dim": dim, "n_stored": 10000, "method": method,
            "top_k": 10, "recall_at_k": recall}


def _latency_row(dim, n_stored, method, mean_us):
    return {"source": chart_exp_j.SYNTHETIC, "dim": dim, "n_stored": n_stored, "method": method,
            "mean_us": mean_us, "mean_us_std": 1.0, "scan_gb_per_s": 10.0,
            "scan_gb_per_s_std": 0.5}


def _capture(monkeypatch):
    figures = {}
    monkeypatch.setattr(chart_exp_j, "_save",
                        lambda fig, output_dir, name, fmt, dpi: figures.setdefault(name, fig))
    return figures


def test_recall_bar_chart_has_only_bars_without_error_bars(monkeypatch, tmp_path):
    figures = _capture(monkeypatch)
    rows = [_recall_row(d, m, 0.9) for d in (256, 1024) for m in chart_exp_j.METHOD_LABELS]

    chart_exp_j.chart_recall_bars(rows, 10000, str(tmp_path), "png", 72)

    ax = figures["expj_recall_at_k_n10000"].axes[0]
    assert ax.containers and all(isinstance(c, BarContainer) and c.errorbar is None
                                 for c in ax.containers)
    assert not ax.collections and not ax.lines and not ax.texts
    plt.close(figures["expj_recall_at_k_n10000"])


def test_latency_chart_uses_log_axes_without_minor_ticks(monkeypatch, tmp_path):
    figures = _capture(monkeypatch)
    rows = [_latency_row(256, n, m, 10.0 * n) for n in (100, 1000)
            for m in chart_exp_j.METHOD_LABELS]

    chart_exp_j.chart_latency_vs_n(rows, 256, str(tmp_path), "png", 72)

    fig = figures["expj_latency_vs_n_d256"]
    ax = fig.axes[0]
    assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
    assert not ax.xaxis.get_minor_ticks() or not ax.xaxis.get_minorticklocs().size
    assert ax.get_legend() is not None
    plt.close(fig)


def test_charts_return_none_without_matching_rows(tmp_path):
    assert chart_exp_j.chart_latency_vs_n([], 256, str(tmp_path), "png", 72) is None
    assert chart_exp_j.chart_recall_bars([], 10000, str(tmp_path), "png", 72) is None
    assert chart_exp_j.chart_hit_rate_vs_threshold([], str(tmp_path), "png", 72) is None
