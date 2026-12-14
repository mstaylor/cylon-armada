import importlib.util
from pathlib import Path

import pytest

CHART = Path(__file__).resolve().parents[1] / "target/shared/scripts/results/chart_vista_cosmic_workers.py"
spec = importlib.util.spec_from_file_location("chart_vista_cosmic_workers", CHART)
chart = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chart)


def grid_row(n, e2e, e2e_std, inf, inf_std):
    return {"world_size": str(n), "end_to_end_s_mean": str(e2e), "end_to_end_s_std": str(e2e_std),
            "inference_s_max_mean": str(inf), "inference_s_max_std": str(inf_std)}


def test_speedup_is_relative_to_one_worker_for_both_measures():
    rows = [grid_row(1, 300.0, 3.0, 240.0, 2.0), grid_row(4, 100.0, 1.0, 60.0, 1.0)]
    assert chart.speedups(rows) == [(1, pytest.approx(1.0), pytest.approx(1.0)),
                                    (4, pytest.approx(3.0), pytest.approx(4.0))]


def test_lambda_point_reads_the_measured_row_at_the_given_data_size_and_workers(tmp_path):
    summary = tmp_path / "final_summary.csv"
    summary.write_text(
        "experiment,arm,series,partition_mb,data_gb,batch_size,workers,phase,n,complete,duration_s_mean,duration_s_std\n"
        "exp1,A,scaling,25,1,512,41,cold_start,1,True,30.0,\n"
        "exp1,A,scaling,25,1,512,41,measured,3,True,24.0,2.5\n")
    assert chart.lambda_point(summary, "exp1", "A", 25, 1, 41) == (41, 24.0, 2.5)


def test_chart_writes_a_file(tmp_path):
    rows = [grid_row(1, 300.0, 3.0, 240.0, 2.0), grid_row(41, 30.0, 0.4, 8.0, 0.2)]
    out = tmp_path / "workers.png"
    chart.draw(rows, (41, 24.0, 2.5), "Title", out, 50)
    assert out.stat().st_size > 0
