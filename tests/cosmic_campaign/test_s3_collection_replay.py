"""Replaying Arm A collection against stored worker results, per summarizer memory and thread count."""

import base64
import importlib.util
import io
import json
import os

import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "target", "aws", "scripts", "experiment",
                     "s3_collection_replay.py")


def _load():
    spec = importlib.util.spec_from_file_location("s3_collection_replay", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


replay = _load()

ACCOUNT_A = "000000000001"
ACCOUNT_B = "000000000002"


def _row(workers, phase="measured", idx=1, arm="A", account=ACCOUNT_A, status="SUCCEEDED", partition=25, data=12.6):
    path = f"results/exp1/{arm}/result-partition-{partition}MB/{data}GB/{phase}{idx}-n{workers}"
    return {
        "experiment": "exp1", "arm": arm, "status": status, "phase": phase, "workers": workers,
        "slot": ["scaling", partition, data, 512, workers, phase, idx],
        "arn": f"arn:aws:states:us-east-1:{account}:execution:wf:{phase}{idx}-n{workers}",
        "result_path": path,
    }


def _manifest():
    return [
        _row(1, partition=100, data=0.0977), _row(2, partition=100, data=0.1953),
        _row(517), _row(517, idx=2), _row(517, phase="warmup", idx=0),
        _row(41), _row(41, arm="B"), _row(328, account=ACCOUNT_B), _row(410, status="FAILED"),
    ]


def test_one_measured_arm_a_run_per_configuration_in_the_account():
    targets = replay.load_targets(_manifest(), account_id=ACCOUNT_A)
    assert sorted(t.workers for t in targets) == [1, 2, 41, 517]
    t517 = [t for t in targets if t.workers == 517][0]
    assert t517.result_path.endswith("measured1-n517")


def test_other_accounts_arms_failures_and_warmups_are_ignored():
    targets = replay.load_targets(_manifest(), account_id=ACCOUNT_B)
    assert [t.workers for t in targets] == [328]


def test_worker_filter_must_include_one_and_two():
    targets = replay.load_targets(_manifest(), account_id=ACCOUNT_A)
    with pytest.raises(ValueError, match="1 and 2"):
        replay.filter_workers(targets, [41, 517])
    assert sorted(t.workers for t in replay.filter_workers(targets, [1, 2, 517])) == [1, 2, 517]


def test_cell_spec_parses_memory_threads_pool_and_function():
    cell = replay.parse_cell("1769:32:64:summarize-replay-m1769-t32")
    assert (cell.memory_mb, cell.fetch_threads, cell.max_pool_connections, cell.function_name) == (
        1769, 32, 64, "summarize-replay-m1769-t32")


@pytest.mark.parametrize("spec", ["1769:32:fn", "x:32:64:fn", "1769:32:16:fn", "1769:0:4:fn", "1769:4:4:"])
def test_malformed_cell_specs_are_rejected(spec):
    with pytest.raises(ValueError):
        replay.parse_cell(spec)


def test_plan_runs_warmup_then_measured_for_each_cell_and_target_in_order():
    targets = replay.load_targets(_manifest(), account_id=ACCOUNT_A)[:2]
    cells = [replay.parse_cell("128:1:1:a"), replay.parse_cell("1769:32:32:b")]
    plan = replay.build_plan(targets, cells, warmup_runs=1, measured_runs=4, replay_prefix="replay/m0")
    assert len(plan) == 2 * 2 * 5
    first = plan[:5]
    assert [p.phase for p in first] == ["warmup", "measured", "measured", "measured", "measured"]
    assert {p.cell.function_name for p in first} == {"a"}
    assert {p.target.result_path for p in first} == {targets[0].result_path}


def test_output_prefixes_are_unique_and_outside_the_original_results():
    targets = replay.load_targets(_manifest(), account_id=ACCOUNT_A)
    cells = [replay.parse_cell("128:1:1:a"), replay.parse_cell("1769:32:32:b")]
    plan = replay.build_plan(targets, cells, warmup_runs=1, measured_runs=4, replay_prefix="replay/m0")
    prefixes = [p.output_prefix for p in plan]
    assert len(set(prefixes)) == len(prefixes)
    for p in plan:
        assert p.output_prefix.startswith("replay/m0/")
        assert not p.output_prefix.startswith(p.target.result_path)


def test_replay_prefix_inside_the_results_tree_is_rejected():
    targets = replay.load_targets(_manifest(), account_id=ACCOUNT_A)
    with pytest.raises(ValueError, match="replay_prefix"):
        replay.build_plan(targets, [replay.parse_cell("128:1:1:a")], 1, 4, replay_prefix="results/exp1/x")


def _tail(billed_ms):
    text = (f"START RequestId: r\nEND RequestId: r\nREPORT RequestId: r\tDuration: {billed_ms - 0.4} ms\t"
            f"Billed Duration: {billed_ms} ms\tMemory Size: 1769 MB\tMax Memory Used: 92 MB\t\n")
    return base64.b64encode(text.encode()).decode()


def test_report_line_is_parsed():
    report = replay.parse_report(_tail(812))
    assert report == {"duration_ms": 811.6, "billed_ms": 812.0, "memory_size_mb": 1769, "max_memory_used_mb": 92}


class _FakeLambda:
    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def invoke(self, FunctionName, InvocationType, LogType, Payload):
        event = json.loads(Payload)
        self.calls.append((FunctionName, InvocationType, LogType, event))
        if self.fail_on and self.fail_on in event["body"]["OUTPUT_PREFIX"]:
            body = json.dumps({"errorMessage": "boom"}).encode()
            return {"StatusCode": 200, "FunctionError": "Unhandled", "Payload": io.BytesIO(body), "LogResult": _tail(5)}
        metrics = {"aggregate_s": 1.5, "list_s": 0.1, "fetch_s": 1.2, "fetch_threads": 32,
                   "max_pool_connections": 32, "memory_mb": 1769, "ranks_aggregated": 517,
                   "bytes_aggregated": 1000}
        body = json.dumps({"statusCode": 200, "body": json.dumps({"message": "ok", **metrics})}).encode()
        return {"StatusCode": 200, "Payload": io.BytesIO(body), "LogResult": _tail(1600)}


class _FakeS3:
    def __init__(self):
        self.puts = {}

    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.puts[(Bucket, Key)] = json.loads(Body)


def _plan(n_targets=2, measured=2):
    targets = replay.load_targets(_manifest(), account_id=ACCOUNT_A)[:n_targets]
    return replay.build_plan(targets, [replay.parse_cell("1769:32:32:fn-a")], warmup_runs=1,
                             measured_runs=measured, replay_prefix="replay/m0")


def test_run_writes_one_payload_per_target_and_invokes_sequentially():
    lam, s3 = _FakeLambda(), _FakeS3()
    rows = replay.run_plan(_plan(), lam, s3, payload_bucket="pb", data_bucket="db")
    assert len(s3.puts) == 2
    for (bucket, key), payload in s3.puts.items():
        assert bucket == "pb"
        assert payload == [{"RESULT_PATH": payload[0]["RESULT_PATH"], "DATA_BUCKET": "db"}]
    assert len(lam.calls) == 6
    assert all(c[1] == "RequestResponse" and c[2] == "Tail" for c in lam.calls)
    event = lam.calls[0][3]["body"]
    assert (event["S3_BUCKET"], event["S3_KEY"]) in s3.puts
    assert event["OUTPUT_PREFIX"].startswith("replay/m0/")
    assert len(rows) == 6


def test_rows_carry_metrics_billed_time_and_identifiers():
    rows = replay.run_plan(_plan(n_targets=1, measured=1), _FakeLambda(), _FakeS3(),
                           payload_bucket="pb", data_bucket="db")
    measured = [r for r in rows if r["phase"] == "measured"][0]
    assert measured["fetch_s"] == 1.2
    assert measured["billed_ms"] == 1600.0
    assert measured["memory_mb"] == 1769
    assert measured["fetch_threads"] == 32
    assert measured["function_name"] == "fn-a"
    assert measured["result_path"]


def test_function_error_stops_the_run_naming_function_and_results():
    with pytest.raises(RuntimeError, match="fn-a") as exc:
        replay.run_plan(_plan(), _FakeLambda(fail_on="measured"), _FakeS3(), payload_bucket="pb", data_bucket="db")
    assert "boom" in str(exc.value)


def test_dry_run_creates_no_aws_clients(monkeypatch, tmp_path, capsys):
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in _manifest()))

    def forbidden(*a, **k):
        raise AssertionError("dry run must not create AWS clients")

    monkeypatch.setattr(replay.boto3, "Session", forbidden)
    replay.main([
        "--manifest", str(manifest), "--account-id", ACCOUNT_A, "--workers", "1", "2", "517",
        "--cell", "128:1:1:fn-a", "--cell", "1769:32:32:fn-b",
        "--warmup-runs", "1", "--measured-runs", "4",
        "--payload-bucket", "pb", "--data-bucket", "db", "--replay-prefix", "replay/m0",
        "--profile", "test-profile", "--region", "us-east-1",
        "--output", str(tmp_path / "out.csv"), "--dry-run",
    ])
    out = capsys.readouterr().out
    assert "30 invocations" in out
    assert not (tmp_path / "out.csv").exists()


def test_cli_requires_every_setting(tmp_path):
    with pytest.raises(SystemExit):
        replay.main(["--manifest", str(tmp_path / "m.jsonl"), "--dry-run"])