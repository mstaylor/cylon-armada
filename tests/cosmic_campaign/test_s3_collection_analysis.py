"""Subexperiment B compared with Subexperiment A after substituting concurrent S3 collection."""

import importlib.util
import math
import os

import pandas as pd
import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "target", "aws", "scripts", "experiment",
                     "s3_collection_analysis.py")


def _load():
    spec = importlib.util.spec_from_file_location("s3_collection_analysis", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analysis = _load()

ACCOUNT = "000000000001"


def _row(workers, duration, account=ACCOUNT, arm="A", phase="measured", status="SUCCEEDED"):
    return {"arm": arm, "status": status, "phase": phase, "workers": workers, "duration_s": duration,
            "slot": ["scaling", 25, 12.6, 512, workers, phase, 1],
            "arn": f"arn:aws:states:us-east-1:{account}:execution:wf:x"}


def test_only_measured_successful_arm_a_executions_in_the_account_are_used():
    rows = [_row(517, 50.0), _row(517, 99.0, account="000000000002"), _row(517, 99.0, arm="B"),
            _row(517, 99.0, phase="warmup"), _row(517, 99.0, status="FAILED")]
    assert list(analysis.arm_a_executions(rows, ACCOUNT).duration_s) == [50.0]


def test_every_execution_is_kept_and_the_median_is_reported():
    summary = analysis.summarize_arm_a(
        analysis.arm_a_executions([_row(517, 90.5), _row(517, 54.7), _row(517, 48.9)], ACCOUNT))
    row = summary.iloc[0]
    assert row.a_executions == 3
    assert row.a_mean_s == pytest.approx((90.5 + 54.7 + 48.9) / 3)
    assert row.a_median_s == pytest.approx(54.7)


def test_single_execution_has_no_standard_deviation():
    summary = analysis.summarize_arm_a(analysis.arm_a_executions([_row(41, 20.0)], ACCOUNT))
    assert summary.a_executions[0] == 1
    assert math.isnan(summary.a_std_s[0])


def test_concurrent_substitution_and_speedups():
    arm_a = analysis.summarize_arm_a(
        analysis.arm_a_executions([_row(517, 50.0), _row(517, 52.0)], ACCOUNT))
    replay = pd.DataFrame([
        {"phase": "measured", "cell_memory_mb": 128, "fetch_threads": 1, "workers": 517,
         "partition_mb": 25, "data_gb": 12.6, "aggregate_s": 25.0},
        {"phase": "measured", "cell_memory_mb": 3008, "fetch_threads": 32, "workers": 517,
         "partition_mb": 25, "data_gb": 12.6, "aggregate_s": 2.0},
        {"phase": "warmup", "cell_memory_mb": 3008, "fetch_threads": 32, "workers": 517,
         "partition_mb": 25, "data_gb": 12.6, "aggregate_s": 99.0},
    ])
    arm_b = pd.DataFrame([{"phase": "measured", "workers": 517, "partition_mb": 25, "data_gb": 12.6,
                           "batch_size": 512, "duration_s_mean": 30.0, "duration_s_std": 3.0}])
    table = analysis.compare(arm_a, replay, arm_b, (128, 1), (3008, 32))
    row = table.iloc[0]
    assert row.a_concurrent_s == pytest.approx(51.0 - 25.0 + 2.0)
    assert row.a_concurrent_median_s == pytest.approx(51.0 - 25.0 + 2.0)
    assert row.speedup_b_over_a == pytest.approx(51.0 / 30.0)
    assert row.speedup_b_over_a_concurrent == pytest.approx(28.0 / 30.0)