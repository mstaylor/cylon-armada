"""Shared DAG compiler fixtures run through the C++ compiler; the Rust dag module runs the same file."""

import json
import os

import pyarrow as pa
import pytest

pytest.importorskip("cylon_armada.dag_compiler")
from cylon_armada.dag_compiler import (  # noqa: E402
    AgentOperator,
    CollectivePattern,
    SchemaMismatchError,
    TransferMode,
    WorkflowDAG,
    check_edges,
    compile_workflow,
)

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "dag_cases.json")
CASES = json.load(open(FIXTURES))["cases"]

SCALARS = {
    "bool": pa.bool_(),
    "int32": pa.int32(),
    "int64": pa.int64(),
    "float32": pa.float32(),
    "float64": pa.float64(),
    "utf8": pa.utf8(),
    "large_utf8": pa.large_utf8(),
}

PATTERNS = {
    "scatter": CollectivePattern.Scatter,
    "scatter_gather": CollectivePattern.ScatterGather,
    "reduce": CollectivePattern.Reduce,
    "point_to_point": CollectivePattern.PointToPoint,
    "broadcast": CollectivePattern.Broadcast,
    "all_gather": CollectivePattern.AllGather,
}

MODES = {TransferMode.ZeroCopy: "zero_copy", TransferMode.Convert: "convert"}


def arrow_type(t):
    if isinstance(t, str):
        return SCALARS[t]
    fsl = t["fixed_size_list"]
    return pa.list_(arrow_field(fsl["item"]), fsl["size"])


def arrow_field(f):
    return pa.field(f["name"], arrow_type(f["type"]), nullable=f["nullable"])


def arrow_schema(fields):
    return pa.schema([arrow_field(f) for f in fields])


def build_dag(case):
    ops = [
        AgentOperator(o["name"], PATTERNS[o["pattern"]],
                      arrow_schema(o["schema_in"]), arrow_schema(o["schema_out"]))
        for o in case["operators"]
    ]
    return WorkflowDAG(ops, [tuple(e) for e in case["edges"]])


def observed(case):
    dag = build_dag(case)
    checks = [
        {"producer": e.producer, "consumer": e.consumer, "mode": MODES[e.mode], "note": e.note}
        for e in check_edges(dag)
    ]
    try:
        plan = compile_workflow(dag)
        names = {v: k for k, v in PATTERNS.items()}
        result = {
            "ok": True,
            "assignments": {k: names[v] for k, v in plan.assignments.items()},
            "edge_modes": [MODES[e.mode] for e in plan.edges],
        }
    except SchemaMismatchError as exc:
        result = {"ok": False, "error": str(exc)}
    return checks, result


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_dag_fixture_matches_cpp_compiler(case):
    checks, result = observed(case)
    if case["expect_check"] is None or case["expect_compile"] is None:
        pytest.fail(f"unrecorded fixture {case['name']}: check={checks} compile={result}")

    assert len(checks) == len(case["expect_check"])
    for got, want in zip(checks, case["expect_check"]):
        assert (got["producer"], got["consumer"], got["mode"]) == (
            want["producer"], want["consumer"], want["mode"])
        assert got["note"].startswith(want["note_prefix"]), got["note"]
        if want["note_prefix"] == "":
            assert got["note"] == ""

    want = case["expect_compile"]
    assert result["ok"] == want["ok"], result
    if want["ok"]:
        assert result["assignments"] == want["assignments"]
        assert result["edge_modes"] == want["edge_modes"]
    else:
        assert result["error"].startswith(want["error_prefix"]), result["error"]