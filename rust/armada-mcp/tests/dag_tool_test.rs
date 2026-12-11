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

mod support;

use serde_json::{json, Value};
use tempfile::TempDir;

fn field(name: &str, ty: Value) -> Value {
    json!({"name": name, "nullable": true, "type": ty})
}

fn embedding(name: &str) -> Value {
    json!([field(
        name,
        json!({"fixed_size_list": {"size": 8, "item": {"name": "item", "nullable": true, "type": "float32"}}})
    )])
}

fn text(name: &str) -> Value {
    json!([field(name, json!("large_utf8"))])
}

fn operators() -> Value {
    json!([
        {"name": "Embed", "pattern": "scatter_gather", "schema_in": text("chunked_text"), "schema_out": embedding("embedding")},
        {"name": "Retrieve", "pattern": "reduce", "schema_in": embedding("embedding"), "schema_out": text("ranked_docs")},
        {"name": "Store", "pattern": "broadcast", "schema_in": embedding("needs"), "schema_out": text("ack")},
    ])
}

#[tokio::test]
async fn check_mode_reports_every_edge() {
    let dir = TempDir::new().unwrap();
    let client = support::client(dir.path()).await;
    let out = support::call(
        &client,
        "compile_dag",
        json!({"operators": operators(), "edges": [["Embed", "Retrieve"], ["Retrieve", "Store"]], "mode": "check"}),
    )
    .await
    .ok();
    let edges = out["edges"].as_array().unwrap();
    assert_eq!(edges.len(), 2);
    assert_eq!(edges[0]["mode"], json!("zero_copy"));
    assert_eq!(edges[1]["mode"], json!("convert"));
    assert_eq!(edges[1]["note"], json!("missing consumer field: needs"));
}

#[tokio::test]
async fn compile_mode_returns_plan_with_assignments() {
    let dir = TempDir::new().unwrap();
    let client = support::client(dir.path()).await;
    let out = support::call(
        &client,
        "compile_dag",
        json!({"operators": operators(), "edges": [["Embed", "Retrieve"]], "mode": "compile"}),
    )
    .await
    .ok();
    assert_eq!(out["edges"][0]["mode"], json!("zero_copy"));
    assert_eq!(out["assignments"]["Embed"], json!("scatter_gather"));
    assert_eq!(out["assignments"]["Store"], json!("broadcast"));
}

#[tokio::test]
async fn compile_mode_mismatch_is_tool_error_with_edge_name() {
    let dir = TempDir::new().unwrap();
    let client = support::client(dir.path()).await;
    let err = support::call(
        &client,
        "compile_dag",
        json!({"operators": operators(), "edges": [["Retrieve", "Store"]], "mode": "compile"}),
    )
    .await
    .err();
    assert!(err.contains("schema_mismatch on edge Retrieve -> Store"), "{err}");
}

#[tokio::test]
async fn unknown_schema_type_is_rejected() {
    let dir = TempDir::new().unwrap();
    let client = support::client(dir.path()).await;
    let ops = json!([
        {"name": "A", "pattern": "scatter", "schema_in": [field("x", json!("decimal128"))], "schema_out": text("y")},
    ]);
    let err = support::call(&client, "compile_dag", json!({"operators": ops, "edges": [], "mode": "check"}))
        .await
        .err();
    assert!(err.contains("decimal128") && err.contains("A"), "{err}");
}
