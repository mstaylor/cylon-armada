// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::path::PathBuf;

use serde_json::{json, Value};

use cylon_armada::dag::{
    check_edges, compile, AgentOperator, CollectivePattern, TransferMode, WorkflowDag,
};
use cylon_armada::schema_json::{schema_from_json, schema_to_json, SchemaJsonError};

fn fixtures() -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/dag_cases.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let doc: Value = serde_json::from_str(&text).unwrap();
    doc["cases"].as_array().unwrap().clone()
}

fn pattern(name: &str) -> CollectivePattern {
    serde_json::from_value(json!(name)).unwrap()
}

fn mode_name(mode: TransferMode) -> String {
    serde_json::to_value(mode).unwrap().as_str().unwrap().to_string()
}

fn pattern_name(p: CollectivePattern) -> String {
    serde_json::to_value(p).unwrap().as_str().unwrap().to_string()
}

fn build_dag(case: &Value) -> WorkflowDag {
    let operators = case["operators"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| AgentOperator {
            name: o["name"].as_str().unwrap().to_string(),
            pattern: pattern(o["pattern"].as_str().unwrap()),
            schema_in: schema_from_json(&o["schema_in"]).unwrap(),
            schema_out: schema_from_json(&o["schema_out"]).unwrap(),
        })
        .collect();
    let edges = case["edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| (e[0].as_str().unwrap().to_string(), e[1].as_str().unwrap().to_string()))
        .collect();
    WorkflowDag { operators, edges }
}

fn case_failures(case: &Value) -> Vec<String> {
    let mut failures = Vec::new();
    let dag = build_dag(case);

    let checks = check_edges(&dag);
    let want_checks = case["expect_check"].as_array().unwrap();
    if checks.len() != want_checks.len() {
        failures.push(format!("check count {} != {}", checks.len(), want_checks.len()));
    }
    for (got, want) in checks.iter().zip(want_checks) {
        let prefix = want["note_prefix"].as_str().unwrap();
        let same = got.producer == want["producer"].as_str().unwrap()
            && got.consumer == want["consumer"].as_str().unwrap()
            && mode_name(got.mode) == want["mode"].as_str().unwrap()
            && got.note.starts_with(prefix)
            && (!prefix.is_empty() || got.note.is_empty());
        if !same {
            failures.push(format!("check {:?} != {}", got, want));
        }
    }

    let want = &case["expect_compile"];
    match (compile(&dag), want["ok"].as_bool().unwrap()) {
        (Ok(plan), true) => {
            let assignments: serde_json::Map<String, Value> = plan
                .assignments
                .iter()
                .map(|(k, v)| (k.clone(), json!(pattern_name(*v))))
                .collect();
            if Value::Object(assignments) != want["assignments"] {
                failures.push(format!("assignments {:?} != {}", plan.assignments, want["assignments"]));
            }
            let modes: Vec<Value> = plan.edges.iter().map(|e| json!(mode_name(e.mode))).collect();
            if Value::Array(modes) != want["edge_modes"] {
                failures.push(format!("edge modes != {}", want["edge_modes"]));
            }
        }
        (Err(e), false) => {
            let prefix = want["error_prefix"].as_str().unwrap();
            if !e.to_string().starts_with(prefix) {
                failures.push(format!("error {:?} lacks prefix {:?}", e.to_string(), prefix));
            }
        }
        (Ok(_), false) => failures.push("compiled but C++ rejects".into()),
        (Err(e), true) => failures.push(format!("rejected but C++ compiles: {e}")),
    }
    failures
}

#[test]
fn every_fixture_matches_the_cpp_compiler() {
    let failures: Vec<String> = fixtures()
        .iter()
        .flat_map(|case| {
            let name = case["name"].as_str().unwrap().to_string();
            case_failures(case).into_iter().map(move |f| format!("{name}: {f}"))
        })
        .collect();
    assert!(failures.is_empty(), "{:#?}", failures);
}

#[test]
fn schema_json_rejects_unknown_type() {
    let err = schema_from_json(&json!([{"name": "d", "nullable": true, "type": "decimal128"}])).unwrap_err();
    assert!(matches!(err, SchemaJsonError::UnknownType(ref t) if t.contains("decimal128")), "{err:?}");
}

#[test]
fn schema_json_requires_nullable() {
    assert!(schema_from_json(&json!([{"name": "x", "type": "int32"}])).is_err());
}

#[test]
fn schema_json_round_trips_every_fixture_schema() {
    for case in fixtures() {
        for op in case["operators"].as_array().unwrap() {
            for key in ["schema_in", "schema_out"] {
                let schema = schema_from_json(&op[key]).unwrap();
                assert_eq!(schema_to_json(&schema), op[key], "{} {}", case["name"], key);
            }
        }
    }
}