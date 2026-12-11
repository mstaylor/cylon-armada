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

#![cfg(feature = "test-bins")]

mod support;

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use armada_mcp::config::ServerConfig;
use arrow::array::{Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::FileWriter;
use arrow::record_batch::RecordBatch;
use serde_json::{json, Value};
use support::{call, client_with, try_call};
use tempfile::TempDir;

const FAKE_RANK: &str = env!("CARGO_BIN_EXE_fake-rank");

struct Env {
    dir: TempDir,
    cfg: ServerConfig,
}

impl Env {
    fn new(mode: &str, timeout_s: u64) -> Self {
        let dir = TempDir::new().unwrap();
        let results = dir.path().join("results");
        let repo = dir.path().join("repos/cylon-armada");
        let sibling = dir.path().join("repos/cylon");
        std::fs::create_dir_all(&results).unwrap();
        git_repo(&repo);
        git_repo(&sibling);
        let mut vars = support::vars(&results);
        vars.insert("ARMADA_REPO_ROOT".into(), repo.to_string_lossy().into());
        vars.insert("ARMADA_RANK_BIN".into(), FAKE_RANK.into());
        vars.insert("ARMADA_RANK_TIMEOUT_S".into(), timeout_s.to_string());
        let mut cfg = ServerConfig::resolve(&vars, None).unwrap();
        cfg.passthrough_env.insert("FAKE_RANK_MODE".into(), mode.into());
        Self { dir, cfg }
    }

    fn results(&self) -> PathBuf {
        self.dir.path().join("results")
    }

    fn repo(&self, name: &str) -> PathBuf {
        self.dir.path().join("repos").join(name)
    }
}

fn git_repo(path: &Path) {
    std::fs::create_dir_all(path).unwrap();
    for args in [
        vec!["init", "-q"],
        vec!["-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "init"],
    ] {
        assert!(Command::new("git").args(&args).current_dir(path).status().unwrap().success());
    }
}

fn head(path: &Path) -> String {
    let out = Command::new("git").args(["rev-parse", "HEAD"]).current_dir(path).output().unwrap();
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

fn generated(world_sizes: Value, seed: u64) -> Value {
    json!({
        "op": "allgather",
        "channel": "direct-redis",
        "world_sizes": world_sizes,
        "payload": {"generate": {"rows": 3, "columns": [{"name": "v", "type": "int64"}, {"name": "e", "type": {"fixed_size_list": {"size": 6, "item": {"name": "item", "nullable": false, "type": "float32"}}}}], "seed": seed}},
        "experiment": "smoke",
    })
}

fn run_dir(env: &Env, out: &Value) -> PathBuf {
    env.results().join("local/smoke").join(out["run_id"].as_str().unwrap())
}

fn int_batch(values: Vec<i64>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
    RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(values))]).unwrap()
}

fn write_ipc(path: &Path, batch: &RecordBatch) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut w = FileWriter::try_new(File::create(path).unwrap(), &batch.schema()).unwrap();
    w.write(batch).unwrap();
    w.finish().unwrap();
}

fn read_ipc(path: &Path) -> RecordBatch {
    let reader = FileReader::try_new(File::open(path).unwrap(), None).unwrap();
    let schema = reader.schema();
    let batches: Vec<RecordBatch> = reader.map(|b| b.unwrap()).collect();
    arrow::compute::concat_batches(&schema, &batches).unwrap()
}

fn ints(batch: &RecordBatch) -> Vec<i64> {
    let col = batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
    (0..col.len()).map(|i| col.value(i)).collect()
}

#[tokio::test]
async fn world_sizes_without_one_or_two_are_rejected() {
    let env = Env::new("ok", 30);
    let c = client_with(env.cfg.clone()).await;
    for sizes in [json!([2, 4]), json!([1, 4]), json!([])] {
        let text = call(&c, "run_collective", generated(sizes.clone(), 1)).await.err();
        let list: Vec<u32> = serde_json::from_value(sizes).unwrap();
        assert_eq!(
            text,
            format!("world_sizes must include 1 (no-distribution baseline) and 2 (smallest distributed case); got {list:?}")
        );
    }
}

#[tokio::test]
async fn world_size_above_local_max_is_rejected() {
    let env = Env::new("ok", 30);
    let c = client_with(env.cfg.clone()).await;
    let text = call(&c, "run_collective", generated(json!([1, 2, 8]), 1)).await.err();
    assert!(text.contains("8") && text.contains("ARMADA_MAX_LOCAL_WORLD_SIZE"), "{text}");
    assert!(!env.results().join("local").exists());
}

#[tokio::test]
async fn caller_cannot_supply_comm_name() {
    let env = Env::new("ok", 30);
    let c = client_with(env.cfg.clone()).await;
    let mut args = generated(json!([1, 2]), 1);
    args["comm_name"] = json!("mine");
    let text = match try_call(&c, "run_collective", args).await {
        Ok(reply) => reply.err(),
        Err(protocol) => protocol,
    };
    assert!(text.contains("comm_name"), "{text}");
}

#[tokio::test]
async fn bad_experiment_name_is_rejected() {
    let env = Env::new("ok", 30);
    let c = client_with(env.cfg.clone()).await;
    for name in ["Exp E", "../x", "", "a_very_long_experiment_name_over_32"] {
        let mut args = generated(json!([1, 2]), 1);
        args["experiment"] = json!(name);
        let text = call(&c, "run_collective", args).await.err();
        assert!(text.contains("experiment"), "{name}: {text}");
    }
    assert!(!env.results().join("local").exists());
}

#[tokio::test]
async fn run_writes_results_under_local_experiment_run_id() {
    let env = Env::new("ok", 30);
    let c = client_with(env.cfg.clone()).await;
    let out = call(&c, "run_collective", generated(json!([1, 2]), 7)).await.ok();
    let run_id = out["run_id"].as_str().unwrap();
    let (stamp, suffix) = run_id.split_once('-').unwrap();
    assert!(chrono::NaiveDateTime::parse_from_str(stamp, "%Y%m%dT%H%M%SZ").is_ok(), "{run_id}");
    assert!(suffix.len() == 8 && suffix.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()), "{run_id}");
    let dir = run_dir(&env, &out);
    assert!(dir.join("run.json").is_file());
    for (n, ranks) in [(1, 1), (2, 2)] {
        for k in 0..ranks {
            assert!(dir.join(format!("w{n}/rank{k}.arrow")).is_file(), "w{n} rank{k}");
        }
        let timing = std::fs::read_to_string(dir.join(format!("w{n}/timing.jsonl"))).unwrap();
        assert_eq!(timing.lines().count(), ranks);
    }
    let results = out["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    for r in results {
        assert_eq!(r["status"], "ok");
        let uri = r["result_uri"].as_str().unwrap();
        assert!(Path::new(uri.strip_prefix("file://").unwrap()).is_file(), "{uri}");
        assert_eq!(r["preview"]["num_rows"], 3);
        assert_eq!(r["preview"]["rows"].as_array().unwrap().len(), 3);
        let e = r["preview"]["rows"][0]["e"].as_array().unwrap();
        assert_eq!(e.len(), 5);
        assert_eq!(e[4], "…");
        assert!(r["timing"]["min_ms"].as_f64().unwrap() <= r["timing"]["max_ms"].as_f64().unwrap());
    }
    assert_eq!(results[0]["distributed"], false);
    assert_eq!(results[1]["distributed"], true);
}

#[tokio::test]
async fn run_json_records_comm_name_and_both_git_commits() {
    let env = Env::new("ok", 30);
    let c = client_with(env.cfg.clone()).await;
    let out = call(&c, "run_collective", generated(json!([1, 2]), 7)).await.ok();
    let run_id = out["run_id"].as_str().unwrap();
    let record: Value =
        serde_json::from_str(&std::fs::read_to_string(run_dir(&env, &out).join("run.json")).unwrap()).unwrap();
    assert_eq!(record["comm_names"]["1"], format!("armada-smoke-{run_id}-w1"));
    assert_eq!(record["comm_names"]["2"], format!("armada-smoke-{run_id}-w2"));
    assert_eq!(record["git"]["cylon_armada"], head(&env.repo("cylon-armada")));
    assert_eq!(record["git"]["cylon"], head(&env.repo("cylon")));
    assert_eq!(record["arguments"]["op"], "allgather");
    assert_eq!(record["arguments"]["world_sizes"], json!([1, 2]));
    let started = chrono::DateTime::parse_from_rfc3339(record["started_at"].as_str().unwrap()).unwrap();
    let ended = chrono::DateTime::parse_from_rfc3339(record["ended_at"].as_str().unwrap()).unwrap();
    assert!(started <= ended);
}

#[tokio::test]
async fn one_failing_rank_kills_the_others_and_reports_its_error() {
    let env = Env::new("fail_rank_1", 30);
    let c = client_with(env.cfg.clone()).await;
    let t = Instant::now();
    let text = call(&c, "run_collective", generated(json!([1, 2]), 7)).await.err();
    assert!(t.elapsed() < Duration::from_secs(10), "took {:?}", t.elapsed());
    let report: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
    assert!(report["error"].as_str().unwrap().contains("world size 2"), "{text}");
    let results = report["results"].as_array().unwrap();
    assert_eq!(results[0]["status"], "ok");
    assert_eq!(results[1]["status"], "failed");
    let ranks = results[1]["ranks"].as_array().unwrap();
    let failed: Vec<&Value> = ranks.iter().filter(|r| r["exit_code"] == 1).collect();
    assert_eq!(failed.len(), 1, "{text}");
    assert_eq!(failed[0]["stderr_json"]["error"], "fake rank 1 failed");
    assert!(ranks.iter().filter(|r| r["exit_code"] != 1).all(|r| r["killed"] == true), "{text}");
}

#[tokio::test]
async fn hung_run_is_killed_at_timeout_and_reports_live_ranks() {
    let env = Env::new("hang", 2);
    let c = client_with(env.cfg.clone()).await;
    let t = Instant::now();
    let text = call(&c, "run_collective", generated(json!([1, 2]), 7)).await.err();
    assert!(t.elapsed() < Duration::from_secs(10), "took {:?}", t.elapsed());
    let report: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
    let results = report["results"].as_array().unwrap();
    assert_eq!(results.len(), 1, "later world sizes must not start: {text}");
    assert_eq!(results[0]["status"], "timed_out");
    assert_eq!(results[0]["alive"], json!([0]));
    assert!(report["error"].as_str().unwrap().contains("ARMADA_RANK_TIMEOUT_S"), "{text}");
}

#[tokio::test]
async fn concurrent_runs_get_distinct_ids_and_dirs() {
    let env = Env::new("ok", 30);
    let c = client_with(env.cfg.clone()).await;
    let (a, b) = tokio::join!(
        call(&c, "run_collective", generated(json!([1, 2]), 1)),
        call(&c, "run_collective", generated(json!([1, 2]), 2)),
    );
    let (a, b) = (a.ok(), b.ok());
    assert_ne!(a["run_id"], b["run_id"]);
    assert!(run_dir(&env, &a).join("run.json").is_file());
    assert!(run_dir(&env, &b).join("run.json").is_file());
}

#[tokio::test]
async fn payload_files_count_must_equal_world_size() {
    let env = Env::new("ok", 30);
    let c = client_with(env.cfg.clone()).await;
    for k in 0..3 {
        write_ipc(&env.results().join(format!("in/p{k}.arrow")), &int_batch(vec![k * 10, k * 10 + 1]));
    }
    let args = |files: Value| {
        json!({"op": "allgather", "channel": "direct-redis", "world_sizes": [1, 2],
               "payload": {"files": files}, "experiment": "smoke"})
    };
    let text = call(&c, "run_collective", args(json!(["in/p0.arrow", "in/p1.arrow", "in/p2.arrow"]))).await.err();
    assert!(text.contains("2") && text.contains("3"), "{text}");
    let text = call(&c, "run_collective", args(json!(["in/p0.arrow", "../outside.arrow"]))).await.err();
    assert!(text.contains("outside"), "{text}");
    let out = call(&c, "run_collective", args(json!(["in/p0.arrow", "in/p1.arrow"]))).await.ok();
    let w2 = run_dir(&env, &out).join("w2");
    assert_eq!(ints(&read_ipc(&w2.join("rank1.arrow"))), vec![10, 11]);
}

#[tokio::test]
async fn generated_payload_is_deterministic_for_seed() {
    let env = Env::new("ok", 30);
    let c = client_with(env.cfg.clone()).await;
    let a = call(&c, "run_collective", generated(json!([1, 2]), 42)).await.ok();
    let b = call(&c, "run_collective", generated(json!([1, 2]), 42)).await.ok();
    let d = call(&c, "run_collective", generated(json!([1, 2]), 43)).await.ok();
    let input = |out: &Value, k: u32| read_ipc(&run_dir(&env, out).join(format!("w2/input/rank{k}.arrow")));
    assert_eq!(input(&a, 0), input(&b, 0));
    assert_eq!(input(&a, 1), input(&b, 1));
    assert_ne!(input(&a, 0), input(&a, 1));
    assert_ne!(input(&a, 0), input(&d, 0));
    assert_eq!(input(&a, 0).num_rows(), 3);
}

#[tokio::test]
async fn job_json_matches_armada_rank_schema() {
    let env = Env::new("ok", 30);
    let c = client_with(env.cfg.clone()).await;
    let out = call(&c, "run_collective", generated(json!([1, 2]), 7)).await.ok();
    let dir = run_dir(&env, &out);
    for (n, ranks) in [(1u32, 1u32), (2, 2)] {
        for k in 0..ranks {
            let text = std::fs::read_to_string(dir.join(format!("w{n}/jobs/rank{k}.json"))).unwrap();
            let raw: serde_json::Map<String, Value> = serde_json::from_str(&text).unwrap();
            let job = armada_rank::job::from_raw(raw).unwrap();
            job.validate().unwrap();
            assert_eq!(job.world_size, n);
            assert_eq!(job.comm_name, format!("armada-smoke-{}-w{n}", out["run_id"].as_str().unwrap()));
        }
    }
}

#[tokio::test]
async fn each_rank_gets_a_distinct_listen_port() {
    let env = Env::new("ok", 30);
    let c = client_with(env.cfg.clone()).await;
    let out = call(&c, "run_collective", generated(json!([1, 2, 4]), 7)).await.ok();
    let timing = std::fs::read_to_string(run_dir(&env, &out).join("w4/timing.jsonl")).unwrap();
    let mut ports: Vec<String> = timing
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap()["listen_port"].as_str().unwrap().to_string())
        .collect();
    ports.sort();
    ports.dedup();
    assert_eq!(ports.len(), 4);
}

#[tokio::test]
async fn written_files_are_listed_as_resources() {
    let env = Env::new("ok", 30);
    let c = client_with(env.cfg.clone()).await;
    let out = call(&c, "run_collective", generated(json!([1, 2]), 7)).await.ok();
    let uris: Vec<String> = c.list_all_resources().await.unwrap().into_iter().map(|r| r.uri.clone()).collect();
    for r in out["results"].as_array().unwrap() {
        assert!(uris.contains(&r["result_uri"].as_str().unwrap().to_string()));
    }
    let run_json = format!("file://{}", run_dir(&env, &out).join("run.json").display());
    assert!(uris.contains(&run_json), "{uris:?}");
    let read = c
        .read_resource(rmcp::model::ReadResourceRequestParams::new(run_json.clone()))
        .await
        .unwrap();
    assert!(format!("{read:?}").contains("comm_names"));
}

#[tokio::test]
#[ignore]
async fn real_ranks_allgather_world_1_and_2_over_direct_redis() {
    let mut env = Env::new("ok", 120);
    env.cfg.rank_bin = PathBuf::from(std::env::var("ARMADA_RANK_BIN").expect("ARMADA_RANK_BIN must be set"));
    let host = std::env::var("CYLON_TEST_REDIS_HOST").expect("CYLON_TEST_REDIS_HOST must be set");
    let port = std::env::var("CYLON_TEST_REDIS_PORT").expect("CYLON_TEST_REDIS_PORT must be set");
    for (k, v) in [
        ("REDIS_HOST", host.as_str()),
        ("REDIS_PORT", port.as_str()),
        ("CYLON_REDIS_NAMESPACE", "armada-mcp-test"),
        ("FMI_MAX_TIMEOUT", "30000"),
        ("FMI_NONBLOCKING", "false"),
        ("FMI_ENABLE_PING", "false"),
        ("ARMADA_ADVERTISE_HOST", "127.0.0.1"),
    ] {
        env.cfg.passthrough_env.insert(k.into(), v.into());
    }
    let c = client_with(env.cfg.clone()).await;
    let out = call(&c, "run_collective", generated(json!([1, 2]), 7)).await.ok();
    let results = out["results"].as_array().unwrap();
    assert_eq!(results[0]["preview"]["num_rows"], 3);
    assert_eq!(results[1]["preview"]["num_rows"], 6);
    assert_eq!(results[1]["distributed"], true);
    let record: Value =
        serde_json::from_str(&std::fs::read_to_string(run_dir(&env, &out).join("run.json")).unwrap()).unwrap();
    assert!(record["redis_cleanup"]["deleted"].as_u64().unwrap() > 0, "{record}");
    assert_eq!(record["redis_cleanup"]["notes"]["w2"], Value::Null, "{record}");
}

#[tokio::test]
async fn saved_context_table_feeds_context_allgather_and_previews() {
    let env = Env::new("ok", 30);
    let c = client_with(env.cfg.clone()).await;
    call(&c, "context_create", json!({"table": "t", "embedding_dim": 4})).await.ok();
    call(&c, "context_put", json!({"table": "t", "context_id": "a", "embedding": [1.0, 0.0, 0.0, 0.0],
                                   "metadata": {"workflow_id": "wf", "response": "answer a"}})).await.ok();
    call(&c, "context_save", json!({"table": "t", "path": "ctx/t.arrow"})).await.ok();
    let out = call(&c, "run_collective", json!({"op": "context_allgather", "channel": "direct-redis", "world_sizes": [1, 2],
                                                "payload": {"files": ["ctx/t.arrow", "ctx/t.arrow"]}, "experiment": "smoke"})).await.ok();
    let preview = &out["results"][0]["preview"];
    assert_eq!(preview["num_rows"], json!(1));
    assert_eq!(preview["rows"][0]["context_id"], json!("a"));
    assert!(preview["rows"][0]["created_at"].is_string(), "{preview}");
}
