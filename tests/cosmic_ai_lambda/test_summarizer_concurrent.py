"""The Arm A summarizer fetches worker results with a configurable number of threads."""

import json
import random
import threading
import time

import pytest

from tests.cosmic_ai_lambda.test_arm_a_buckets import _ListingS3

import summarizer  # noqa: E402

BUCKET = "cosmicai"
PREFIX = "res/run1"
PAYLOAD = ("cosmicai", "temp-results/items.json")


def _objects(n):
    items = [{"RESULT_PATH": PREFIX, "DATA_BUCKET": BUCKET, "S3_BUCKET": BUCKET}]
    objects = {PAYLOAD: json.dumps(items).encode()}
    for rank in range(n):
        objects[(BUCKET, f"{PREFIX}/{rank:04d}.json")] = json.dumps([{"rank": rank}]).encode()
    return objects


class _TrackingS3(_ListingS3):
    def __init__(self, objects, delay_s=0.0, jitter=False):
        super().__init__(objects)
        self.delay_s = delay_s
        self.jitter = jitter
        self.active = 0
        self.max_active = 0
        self.rng = random.Random(7)

    def get_object(self, Bucket, Key):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            delay = self.delay_s * (self.rng.random() if self.jitter else 1.0)
        try:
            if Key.endswith(".json") and Key.startswith(PREFIX):
                time.sleep(delay)
            return super().get_object(Bucket, Key)
        finally:
            with self.lock:
                self.active -= 1


def _run(monkeypatch, s3, threads, pool, body_extra=None):
    created = {}

    def client(name, **kwargs):
        created["name"] = name
        created["config"] = kwargs.get("config")
        return s3

    monkeypatch.setattr(summarizer.boto3, "client", client)
    if threads is None:
        monkeypatch.delenv("SUMMARIZER_FETCH_THREADS", raising=False)
    else:
        monkeypatch.setenv("SUMMARIZER_FETCH_THREADS", str(threads))
    if pool is None:
        monkeypatch.delenv("SUMMARIZER_MAX_POOL_CONNECTIONS", raising=False)
    else:
        monkeypatch.setenv("SUMMARIZER_MAX_POOL_CONNECTIONS", str(pool))
    body = {"S3_BUCKET": PAYLOAD[0], "S3_KEY": PAYLOAD[1]}
    body.update(body_extra or {})
    response = summarizer.lambda_handler({"body": body}, None)
    return response, created


def _combined(s3, prefix=PREFIX):
    return json.loads(s3.objects[(BUCKET, f"{prefix}/combined_data.json")])


def _metrics(s3, prefix=PREFIX):
    return json.loads(s3.objects[(BUCKET, f"{prefix}/aggregate_metrics.json")])


def test_concurrent_fetch_matches_sequential_output(monkeypatch):
    sequential = _TrackingS3(_objects(50))
    _run(monkeypatch, sequential, threads=1, pool=1)
    concurrent = _TrackingS3(_objects(50))
    _run(monkeypatch, concurrent, threads=8, pool=8)
    assert _combined(concurrent) == _combined(sequential)
    assert _metrics(concurrent)["ranks_aggregated"] == 50
    assert _metrics(concurrent)["bytes_aggregated"] == _metrics(sequential)["bytes_aggregated"]


def test_combined_output_follows_listing_order_under_concurrency(monkeypatch):
    s3 = _TrackingS3(_objects(40), delay_s=0.01, jitter=True)
    _run(monkeypatch, s3, threads=16, pool=16)
    assert [row["rank"] for row in _combined(s3)] == list(range(40))


def test_fetches_overlap_when_threads_above_one(monkeypatch):
    s3 = _TrackingS3(_objects(32), delay_s=0.02)
    _run(monkeypatch, s3, threads=8, pool=8)
    assert s3.max_active >= 4


def test_one_thread_fetches_sequentially(monkeypatch):
    s3 = _TrackingS3(_objects(16), delay_s=0.005)
    _run(monkeypatch, s3, threads=1, pool=1)
    assert s3.max_active == 1


def test_metrics_report_thread_count_and_phase_times(monkeypatch):
    s3 = _TrackingS3(_objects(10))
    response, _ = _run(monkeypatch, s3, threads=4, pool=8)
    metrics = _metrics(s3)
    assert metrics["fetch_threads"] == 4
    assert metrics["max_pool_connections"] == 8
    for key in ("list_s", "fetch_s", "aggregate_s"):
        assert metrics[key] >= 0.0
    assert metrics["fetch_s"] <= metrics["aggregate_s"]
    assert json.loads(response["body"])["fetch_threads"] == 4


def test_client_uses_configured_pool_size(monkeypatch):
    s3 = _TrackingS3(_objects(3))
    _, created = _run(monkeypatch, s3, threads=2, pool=24)
    assert created["name"] == "s3"
    assert created["config"].max_pool_connections == 24


def test_missing_thread_count_is_an_error_naming_it(monkeypatch):
    with pytest.raises(KeyError, match="SUMMARIZER_FETCH_THREADS"):
        _run(monkeypatch, _TrackingS3(_objects(2)), threads=None, pool=4)


def test_missing_pool_size_is_an_error_naming_it(monkeypatch):
    with pytest.raises(KeyError, match="SUMMARIZER_MAX_POOL_CONNECTIONS"):
        _run(monkeypatch, _TrackingS3(_objects(2)), threads=2, pool=None)


@pytest.mark.parametrize("threads,pool", [(0, 4), (-1, 4), (8, 4), (2, 0)])
def test_invalid_thread_or_pool_values_are_rejected(monkeypatch, threads, pool):
    with pytest.raises(ValueError):
        _run(monkeypatch, _TrackingS3(_objects(2)), threads=threads, pool=pool)


def test_output_prefix_in_event_leaves_original_results_untouched(monkeypatch):
    s3 = _TrackingS3(_objects(5))
    _run(monkeypatch, s3, threads=2, pool=2, body_extra={"OUTPUT_PREFIX": "replay/t2"})
    assert (BUCKET, f"{PREFIX}/combined_data.json") not in s3.objects
    assert [row["rank"] for row in _combined(s3, "replay/t2")] == list(range(5))
    assert _metrics(s3, "replay/t2")["ranks_aggregated"] == 5


def test_earlier_outputs_in_the_prefix_are_not_reaggregated(monkeypatch):
    objects = _objects(3)
    objects[(BUCKET, f"{PREFIX}/combined_data.json")] = json.dumps([{"rank": 99}]).encode()
    objects[(BUCKET, f"{PREFIX}/aggregate_metrics.json")] = json.dumps({"x": 1}).encode()
    s3 = _TrackingS3(objects)
    _run(monkeypatch, s3, threads=2, pool=2, body_extra={"OUTPUT_PREFIX": "replay/t2"})
    assert [row["rank"] for row in _combined(s3, "replay/t2")] == [0, 1, 2]