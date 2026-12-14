import importlib.util
from pathlib import Path

import pytest

CHART = Path(__file__).resolve().parents[1] / "target/shared/scripts/results/chart_vista_cosmic_gpu.py"
spec = importlib.util.spec_from_file_location("chart_vista_cosmic_gpu", CHART)
chart = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chart)


def row(data_gb, gpu, gpu_std, cpu, cpu_std, lam, lam_std):
    return {"data_gb": str(data_gb), "gpu_e2e_s_mean": str(gpu), "gpu_e2e_s_std": str(gpu_std),
            "cpu_e2e_s_mean": str(cpu), "cpu_e2e_s_std": str(cpu_std),
            "lambda_e2e_s_mean": str(lam), "lambda_e2e_s_std": str(lam_std)}


def test_throughput_is_data_over_end_to_end_time_with_first_order_spread():
    out = chart.throughput(row(1000, 200.0, 4.0, 500.0, 0.0, 250.0, 10.0))
    assert out["gpu"] == pytest.approx((5.0, 0.1))
    assert out["cpu"] == pytest.approx((2.0, 0.0))
    assert out["lambda"] == pytest.approx((4.0, 0.16))


def test_every_chart_writes_a_file(tmp_path):
    rows = [row(100, 70, 1, 92, 1, 64, 8), row(1000, 194, 1, 498, 1, 237, 14)]
    for name, draw in chart.CHARTS.items():
        out = tmp_path / f"{name}.png"
        draw(rows, "Title {world_size}", out, 50, {"world_size": "768", "gpu_nodes": "11", "cpu_nodes": "32"})
        assert out.stat().st_size > 0
