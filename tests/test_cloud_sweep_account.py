"""cloud_sweep takes the AWS account, region and results bucket from the command line."""

import importlib.util
import logging
import os

import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "target", "aws", "scripts", "experiment", "cloud_sweep.py")


def _load():
    spec = importlib.util.spec_from_file_location("cloud_sweep", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sweep = _load()

ACCOUNT = "000000000001"
OTHER_ACCOUNT = "000000000002"
BASE = ["--arch", "lambda-python", "--scenario", "hydrology", "--world-sizes", "1", "2", "--runs", "1",
        "--region", "us-west-2", "--results-bucket", "test-results-bucket"]


def _forbid_clients(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("no AWS client may be created")

    monkeypatch.setattr(sweep.boto3, "client", forbidden)


def test_module_holds_no_account_id():
    assert not hasattr(sweep, "ACCOUNT_ID")
    assert not hasattr(sweep, "REGION")
    assert not hasattr(sweep, "RESULTS_BUCKET")


def test_state_machine_arn_uses_the_given_region_and_account():
    arn = sweep.state_machine_arn("us-west-2", ACCOUNT, "lambda-python")
    assert arn == f"arn:aws:states:us-west-2:{ACCOUNT}:stateMachine:cylon-armada-python-workflow"


def test_dry_run_uses_the_command_line_account_and_creates_no_clients(monkeypatch, caplog):
    _forbid_clients(monkeypatch)
    with caplog.at_level(logging.INFO):
        sweep.main(BASE + ["--account-id", ACCOUNT, "--dry-run"])
    text = caplog.text
    assert f"arn:aws:states:us-west-2:{ACCOUNT}:stateMachine:cylon-armada-python-workflow" in text
    assert "s3://test-results-bucket/" in text


@pytest.mark.parametrize("missing", ["--account-id", "--region", "--results-bucket"])
def test_account_region_and_bucket_are_required(missing):
    argv = BASE + ["--account-id", ACCOUNT, "--dry-run"]
    i = argv.index(missing)
    del argv[i:i + 2]
    with pytest.raises(SystemExit):
        sweep.main(argv)


def test_live_run_stops_when_credentials_belong_to_another_account(monkeypatch):
    started = []

    class _Sts:
        def get_caller_identity(self):
            return {"Account": OTHER_ACCOUNT}

    class _Sfn:
        def start_execution(self, **kwargs):
            started.append(kwargs)

    clients = {"sts": _Sts(), "stepfunctions": _Sfn()}
    monkeypatch.setattr(sweep.boto3, "client", lambda name, **kw: clients[name])
    with pytest.raises(SystemExit, match=OTHER_ACCOUNT):
        sweep.main(BASE + ["--account-id", ACCOUNT])
    assert started == []