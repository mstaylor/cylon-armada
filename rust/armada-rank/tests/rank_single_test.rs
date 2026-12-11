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

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;

use arrow::array::{Float64Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::FileWriter;
use arrow::record_batch::RecordBatch;
use serde_json::{json, Value};
use tempfile::TempDir;

use cylon_armada::context::{ContextMetadata, ContextTable};

const BIN: &str = env!("CARGO_BIN_EXE_armada-rank");

const CONNECTION_VARS: &[&str] = &[
    "REDIS_HOST",
    "REDIS_PORT",
    "TCPUNCH_HOST",
    "TCPUNCH_PORT",
    "FMI_MAX_TIMEOUT",
    "FMI_NONBLOCKING",
    "FMI_ENABLE_PING",
    "CYLON_REDIS_NAMESPACE",
    "ARMADA_JOB_RANK",
];

fn data_batch() -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("score", DataType::Float64, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(Float64Array::from(vec![0.5, 1.5, 2.5])),
        ],
    )
    .unwrap()
}

fn write_ipc(path: &Path, batch: &RecordBatch) {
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

struct Run {
    dir: TempDir,
}

impl Run {
    fn new() -> Self {
        Self { dir: TempDir::new().unwrap() }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn job(&self, op: &str, extra: Value) -> Value {
        let mut job = json!({
            "op": op,
            "channel": "direct-redis",
            "comm_name": "armada-test-single",
            "world_size": 1,
            "rank": 0,
            "output": self.path("out.arrow"),
            "timing_output": self.path("timing.json"),
        });
        for (k, v) in extra.as_object().unwrap() {
            job[k] = v.clone();
        }
        job
    }

    fn run(&self, job: &Value, env: &[(&str, &str)]) -> Output {
        let job_path = self.path("job.json");
        std::fs::write(&job_path, serde_json::to_vec(job).unwrap()).unwrap();
        let mut cmd = Command::new(BIN);
        cmd.arg("--job").arg(&job_path);
        for var in CONNECTION_VARS {
            cmd.env_remove(var);
        }
        for (k, v) in env {
            cmd.env(k, v);
        }
        cmd.output().unwrap()
    }

    fn timing(&self) -> Value {
        let text = std::fs::read_to_string(self.path("timing.json")).unwrap();
        serde_json::from_str(text.trim()).unwrap()
    }
}

fn stderr_error(out: &Output) -> Value {
    let text = String::from_utf8_lossy(&out.stderr);
    let line = text.lines().last().unwrap_or_else(|| panic!("no stderr; stdout={:?}", out.stdout));
    serde_json::from_str(line).unwrap_or_else(|e| panic!("stderr is not JSON ({e}): {text}"))
}

fn assert_success(out: &Output) {
    assert!(
        out.status.success(),
        "exit {:?}: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn world_one_data_ops_write_input_unchanged() {
    for op in ["broadcast", "gather", "allgather", "allreduce", "all_to_all"] {
        let run = Run::new();
        let input = run.path("in.arrow");
        write_ipc(&input, &data_batch());
        let job = run.job(op, json!({"input": input, "root": 0, "reduce_op": "sum"}));
        let out = run.run(&job, &[]);
        assert_success(&out);
        assert_eq!(read_ipc(&run.path("out.arrow")), data_batch(), "{op}");
        let timing = run.timing();
        assert_eq!(timing["distributed"], json!(false), "{op}");
        assert_eq!(timing["op"], json!(op));
        assert_eq!(timing["rank"], json!(0));
        assert_eq!(timing["world_size"], json!(1));
        assert_eq!(timing["comm_name"], json!("armada-test-single"));
    }
}

#[test]
fn world_one_barrier_succeeds_without_input() {
    let run = Run::new();
    let out = run.run(&run.job("barrier", json!({})), &[]);
    assert_success(&out);
    assert_eq!(run.timing()["distributed"], json!(false));
}

fn context_input(run: &Run) -> PathBuf {
    let mut table = ContextTable::new(4).unwrap();
    table.put("a", &[1.0, 0.0, 0.0, 0.0], ContextMetadata::default()).unwrap();
    table.put("b", &[0.0, 1.0, 0.0, 0.0], ContextMetadata::default()).unwrap();
    let path = run.path("ctx.arrow");
    write_ipc(&path, &table.batch().clone());
    path
}

fn context_ids(path: &Path) -> Vec<String> {
    let mut table = ContextTable::from_record_batch(read_ipc(path)).unwrap();
    let mut ids: Vec<String> = ["a", "b"].iter().filter(|id| table.get(id).is_some()).map(|s| s.to_string()).collect();
    ids.sort();
    ids
}

#[test]
fn world_one_context_broadcast_round_trips_table() {
    let run = Run::new();
    let input = context_input(&run);
    let out = run.run(&run.job("context_broadcast", json!({"input": input, "root": 0})), &[]);
    assert_success(&out);
    assert_eq!(context_ids(&run.path("out.arrow")), vec!["a", "b"]);
}

#[test]
fn world_one_context_allgather_round_trips_table() {
    let run = Run::new();
    let input = context_input(&run);
    let out = run.run(&run.job("context_allgather", json!({"input": input})), &[]);
    assert_success(&out);
    assert_eq!(context_ids(&run.path("out.arrow")), vec!["a", "b"]);
}

#[test]
fn missing_root_for_broadcast_is_an_error_naming_root() {
    let run = Run::new();
    let input = run.path("in.arrow");
    write_ipc(&input, &data_batch());
    let out = run.run(&run.job("broadcast", json!({"input": input})), &[]);
    assert_eq!(out.status.code(), Some(1));
    let err = stderr_error(&out);
    assert!(err["error"].as_str().unwrap().contains("root"), "{err}");
    assert_eq!(err["op"], json!("broadcast"));
    assert_eq!(err["comm_name"], json!("armada-test-single"));
    assert_eq!(err["world_size"], json!(1));
    assert!(!run.path("out.arrow").exists());
}

#[test]
fn root_outside_world_is_rejected() {
    let run = Run::new();
    let input = run.path("in.arrow");
    write_ipc(&input, &data_batch());
    let out = run.run(&run.job("broadcast", json!({"input": input, "root": 1})), &[]);
    assert_eq!(out.status.code(), Some(1));
    assert!(stderr_error(&out)["error"].as_str().unwrap().contains("root"));
}

#[test]
fn missing_reduce_op_for_allreduce_is_rejected() {
    let run = Run::new();
    let input = run.path("in.arrow");
    write_ipc(&input, &data_batch());
    let out = run.run(&run.job("allreduce", json!({"input": input})), &[]);
    assert_eq!(out.status.code(), Some(1));
    assert!(stderr_error(&out)["error"].as_str().unwrap().contains("reduce_op"));
}

#[test]
fn missing_input_for_data_op_is_rejected() {
    let run = Run::new();
    let out = run.run(&run.job("allgather", json!({})), &[]);
    assert_eq!(out.status.code(), Some(1));
    assert!(stderr_error(&out)["error"].as_str().unwrap().contains("input"));
}

#[test]
fn empty_comm_name_is_rejected() {
    let run = Run::new();
    let out = run.run(&run.job("barrier", json!({"comm_name": ""})), &[]);
    assert_eq!(out.status.code(), Some(1));
    assert!(stderr_error(&out)["error"].as_str().unwrap().contains("comm_name"));
}

#[test]
fn world_one_scatter_and_reduce_write_input() {
    for op in ["scatter", "reduce"] {
        let run = Run::new();
        let input = run.path("in.arrow");
        write_ipc(&input, &data_batch());
        let out = run.run(&run.job(op, json!({"input": input, "root": 0, "reduce_op": "sum"})), &[]);
        assert_success(&out);
        assert_eq!(read_ipc(&run.path("out.arrow")), data_batch(), "{op}");
    }
}

#[test]
fn env_overrides_job_file_rank() {
    let run = Run::new();
    let out = run.run(&run.job("barrier", json!({"rank": 5})), &[("ARMADA_JOB_RANK", "0")]);
    assert_success(&out);
    assert_eq!(run.timing()["rank"], json!(0));
}

#[test]
fn rank_placeholder_in_paths_is_filled_with_the_rank() {
    let run = Run::new();
    let input = run.path("in_0.arrow");
    write_ipc(&input, &data_batch());
    let job = run.job(
        "allgather",
        json!({
            "input": run.path("in_{rank}.arrow"),
            "output": run.path("rank{rank}.arrow"),
            "timing_output": run.path("timing_{rank}.json"),
        }),
    );
    let out = run.run(&job, &[]);
    assert_success(&out);
    assert_eq!(read_ipc(&run.path("rank0.arrow")), data_batch());
    assert!(run.path("timing_0.json").exists());
}

#[test]
fn distributed_job_without_redis_env_names_the_missing_variable() {
    let run = Run::new();
    let input = run.path("in.arrow");
    write_ipc(&input, &data_batch());
    let job = run.job("allgather", json!({"input": input, "world_size": 2}));
    let out = run.run(&job, &[]);
    assert_eq!(out.status.code(), Some(1));
    assert!(stderr_error(&out)["error"].as_str().unwrap().contains("REDIS_HOST"));
}

#[test]
fn redis_mailbox_channel_reports_not_built() {
    let run = Run::new();
    let input = run.path("in.arrow");
    write_ipc(&input, &data_batch());
    let job = run.job("allgather", json!({"input": input, "world_size": 2, "channel": "redis"}));
    let out = run.run(&job, &[]);
    assert_eq!(out.status.code(), Some(1));
    let msg = stderr_error(&out)["error"].as_str().unwrap().to_string();
    assert!(msg.contains("Redis mailbox channel"), "{msg}");
    assert!(!msg.to_lowercase().contains("fmi"), "{msg}");
}