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

use rmcp::service::RunningService;
use rmcp::RoleClient;
use serde_json::{json, Value};
use tempfile::TempDir;

type Client = RunningService<RoleClient, ()>;

async fn create(client: &Client, table: &str, extra: Value) -> support::Reply {
    let mut args = json!({"table": table, "embedding_dim": 4});
    for (k, v) in extra.as_object().unwrap() {
        args[k] = v.clone();
    }
    support::call(client, "context_create", args).await
}

async fn put(client: &Client, table: &str, id: &str, embedding: Value) -> support::Reply {
    support::call(
        client,
        "context_put",
        json!({"table": table, "context_id": id, "embedding": embedding,
               "metadata": {"workflow_id": "wf", "response": format!("answer {id}")}}),
    )
    .await
}

async fn get(client: &Client, table: &str, id: &str) -> Value {
    support::call(client, "context_get", json!({"table": table, "context_id": id})).await.ok()
}

#[tokio::test]
async fn create_put_get_search_round_trip() {
    let dir = TempDir::new().unwrap();
    let client = support::client(dir.path()).await;
    let created = create(&client, "t", json!({})).await.ok();
    assert_eq!(created["embedding_dim"], json!(4));
    let stored = put(&client, "t", "a", json!([1.0, 0.0, 0.0, 0.0])).await.ok();
    assert_eq!(stored["size"], json!(1));
    let found = get(&client, "t", "a").await;
    assert_eq!(found["found"], json!(true));
    assert_eq!(found["record"]["workflow_id"], json!("wf"));
    assert_eq!(found["record"]["response"], json!("answer a"));
    let hits = support::call(
        &client,
        "context_search",
        json!({"table": "t", "query": [1.0, 0.0, 0.0, 0.0], "threshold": 0.5, "top_k": 5}),
    )
    .await
    .ok();
    assert_eq!(hits.as_array().unwrap().len(), 1);
    assert_eq!(hits[0]["context_id"], json!("a"));
    assert_eq!(hits[0]["workflow_id"], json!("wf"));
    assert_eq!(hits[0]["response"], json!("answer a"));
    assert!(hits[0]["similarity"].as_f64().unwrap() > 0.99);
    assert_eq!(get(&client, "t", "missing").await, json!({"found": false}));
}

#[tokio::test]
async fn search_with_no_hits_returns_empty_list() {
    let dir = TempDir::new().unwrap();
    let client = support::client(dir.path()).await;
    create(&client, "t", json!({})).await.ok();
    put(&client, "t", "a", json!([1.0, 0.0, 0.0, 0.0])).await.ok();
    let hits = support::call(
        &client,
        "context_search",
        json!({"table": "t", "query": [0.0, 1.0, 0.0, 0.0], "threshold": 0.9, "top_k": 5}),
    )
    .await
    .ok();
    assert_eq!(hits, json!([]));
}

#[tokio::test]
async fn put_wrong_dimension_names_expected_and_received() {
    let dir = TempDir::new().unwrap();
    let client = support::client(dir.path()).await;
    create(&client, "t", json!({})).await.ok();
    let err = put(&client, "t", "a", json!([1.0, 0.0, 0.0])).await.err();
    assert!(err.contains("expected 4") && err.contains("received 3"), "{err}");
}

#[tokio::test]
async fn search_wrong_dimension_is_an_error_not_empty() {
    let dir = TempDir::new().unwrap();
    let client = support::client(dir.path()).await;
    create(&client, "t", json!({})).await.ok();
    let err = support::call(
        &client,
        "context_search",
        json!({"table": "t", "query": [1.0, 0.0], "threshold": 0.5, "top_k": 5}),
    )
    .await
    .err();
    assert!(err.contains("expected 4") && err.contains("received 2"), "{err}");
}

#[tokio::test]
async fn capacity_evicts_and_reports_evictions() {
    let dir = TempDir::new().unwrap();
    let client = support::client(dir.path()).await;
    create(&client, "t", json!({"capacity": 2})).await.ok();
    put(&client, "t", "a", json!([1.0, 0.0, 0.0, 0.0])).await.ok();
    put(&client, "t", "b", json!([0.0, 1.0, 0.0, 0.0])).await.ok();
    let third = put(&client, "t", "c", json!([0.0, 0.0, 1.0, 0.0])).await.ok();
    assert_eq!(third["size"], json!(2));
    assert_eq!(third["evictions"], json!(1));
    assert_eq!(get(&client, "t", "a").await, json!({"found": false}));
    assert_eq!(get(&client, "t", "c").await["found"], json!(true));
}

#[tokio::test]
async fn save_then_load_restores_rows() {
    let dir = TempDir::new().unwrap();
    let client = support::client(dir.path()).await;
    create(&client, "t", json!({})).await.ok();
    put(&client, "t", "a", json!([1.0, 0.0, 0.0, 0.0])).await.ok();
    put(&client, "t", "b", json!([0.0, 1.0, 0.0, 0.0])).await.ok();
    let saved = support::call(&client, "context_save", json!({"table": "t", "path": "ctx/t.arrow"})).await.ok();
    assert_eq!(saved["rows"], json!(2));
    assert!(dir.path().join("ctx/t.arrow").exists());
    let loaded = support::call(&client, "context_load", json!({"table": "u", "path": "ctx/t.arrow"})).await.ok();
    assert_eq!(loaded["rows"], json!(2));
    assert_eq!(get(&client, "u", "b").await["record"]["response"], json!("answer b"));
}

#[tokio::test]
async fn save_path_escaping_results_root_is_rejected() {
    let dir = TempDir::new().unwrap();
    let outside = TempDir::new().unwrap();
    std::os::unix::fs::symlink(outside.path(), dir.path().join("link")).unwrap();
    std::os::unix::fs::symlink(outside.path().join("dangling_target.arrow"), dir.path().join("dangling")).unwrap();
    let client = support::client(dir.path()).await;
    create(&client, "t", json!({})).await.ok();
    let absolute = outside.path().join("x.arrow");
    for path in ["../x.arrow", absolute.to_str().unwrap(), "link/x.arrow", "ok/../../x.arrow", "dangling", "dangling/x.arrow"] {
        let err = support::call(&client, "context_save", json!({"table": "t", "path": path})).await.err();
        assert!(err.contains("outside"), "{path}: {err}");
    }
    assert!(!outside.path().join("x.arrow").exists());
    assert!(!outside.path().join("dangling_target.arrow").exists());
}

#[tokio::test]
async fn create_duplicate_table_is_rejected() {
    let dir = TempDir::new().unwrap();
    let client = support::client(dir.path()).await;
    create(&client, "t", json!({})).await.ok();
    let err = create(&client, "t", json!({})).await.err();
    assert!(err.contains("already exists"), "{err}");
}

#[tokio::test]
async fn zero_embedding_dim_is_rejected() {
    let dir = TempDir::new().unwrap();
    let client = support::client(dir.path()).await;
    let err = create(&client, "t", json!({"embedding_dim": 0})).await.err();
    assert!(err.contains("embedding_dim"), "{err}");
}

#[tokio::test]
async fn unknown_table_is_an_error() {
    let dir = TempDir::new().unwrap();
    let client = support::client(dir.path()).await;
    let err = support::call(&client, "context_get", json!({"table": "nope", "context_id": "a"})).await.err();
    assert!(err.contains("nope"), "{err}");
}

#[tokio::test]
async fn saved_table_is_an_arrow_ipc_file_that_rank_inputs_accept() {
    let dir = TempDir::new().unwrap();
    let client = support::client(dir.path()).await;
    create(&client, "t", json!({})).await.ok();
    put(&client, "t", "a", json!([1.0, 0.0, 0.0, 0.0])).await.ok();
    put(&client, "t", "b", json!([0.0, 1.0, 0.0, 0.0])).await.ok();
    support::call(&client, "context_save", json!({"table": "t", "path": "ctx/t.arrow"})).await.ok();
    let file = std::fs::File::open(dir.path().join("ctx/t.arrow")).unwrap();
    let reader = arrow::ipc::reader::FileReader::try_new(file, None).expect("context_save must write the Arrow IPC file format");
    let rows: usize = reader.map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(rows, 2);
}

#[tokio::test]
async fn load_reads_an_arrow_ipc_file_written_like_rank_outputs() {
    let dir = TempDir::new().unwrap();
    let mut table = cylon_armada::context::ContextTable::new(4).unwrap();
    let metadata = cylon_armada::context::ContextMetadata {
        workflow_id: "wf".into(),
        response: "from rank".into(),
        model_id: "m".into(),
        input_tokens: 0,
        output_tokens: 0,
        cost_usd: 0.0,
    };
    table.put("r", &[1.0, 0.0, 0.0, 0.0], metadata).unwrap();
    let batch = table.batch().clone();
    let file = std::fs::File::create(dir.path().join("rank0.arrow")).unwrap();
    let mut writer = arrow::ipc::writer::FileWriter::try_new(file, &batch.schema()).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let client = support::client(dir.path()).await;
    let loaded = support::call(&client, "context_load", json!({"table": "u", "path": "rank0.arrow"})).await.ok();
    assert_eq!(loaded["rows"], json!(1));
    assert_eq!(get(&client, "u", "r").await["record"]["response"], json!("from rank"));
}
