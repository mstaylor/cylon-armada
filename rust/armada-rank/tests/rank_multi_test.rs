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
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;

use arrow::array::{Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::FileWriter;
use arrow::record_batch::RecordBatch;
use serde_json::{json, Value};
use tempfile::TempDir;

use cylon_armada::context::{ContextMetadata, ContextTable};

const BIN: &str = env!("CARGO_BIN_EXE_armada-rank");
const WORLD_SIZES: &[u32] = &[1, 2, 4];

fn redis() -> (String, String) {
    (
        std::env::var("CYLON_TEST_REDIS_HOST").expect("CYLON_TEST_REDIS_HOST must be set"),
        std::env::var("CYLON_TEST_REDIS_PORT").expect("CYLON_TEST_REDIS_PORT must be set"),
    )
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn comm_name(test: &str, world_size: u32) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("armada-test-{test}-{world_size}-{}-{nanos}", std::process::id())
}

fn int_batch(values: Vec<i64>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
    RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(values))]).unwrap()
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

fn ints(batch: &RecordBatch) -> Vec<i64> {
    let col = batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
    (0..col.len()).map(|i| col.value(i)).collect()
}

struct World {
    dir: TempDir,
    size: u32,
}

impl World {
    fn new(size: u32) -> Self {
        Self { dir: TempDir::new().unwrap(), size }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn input(&self, rank: u32) -> PathBuf {
        self.path(&format!("in_{rank}.arrow"))
    }

    fn output(&self, rank: u32) -> PathBuf {
        self.path(&format!("out_{rank}.arrow"))
    }

    fn timing(&self, rank: u32) -> Value {
        let text = std::fs::read_to_string(self.path(&format!("timing_{rank}.json"))).unwrap();
        serde_json::from_str(text.trim()).unwrap()
    }

    fn run(&self, test: &str, op: &str, extra: Value) {
        for out in self.outputs(test, op, extra) {
            assert!(
                out.status.success(),
                "{test} N={}: {}",
                self.size,
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    fn outputs(&self, test: &str, op: &str, extra: Value) -> Vec<std::process::Output> {
        let mut job = json!({
            "op": op,
            "channel": "direct-redis",
            "comm_name": comm_name(test, self.size),
            "world_size": self.size,
            "input": self.path("in_{rank}.arrow"),
            "output": self.path("out_{rank}.arrow"),
            "timing_output": self.path("timing_{rank}.json"),
        });
        for (k, v) in extra.as_object().unwrap() {
            job[k] = v.clone();
        }
        let job_path = self.path("job.json");
        std::fs::write(&job_path, serde_json::to_vec(&job).unwrap()).unwrap();
        let (host, port) = redis();
        let children: Vec<Child> = (0..self.size)
            .map(|_| {
                Command::new(BIN)
                    .arg("--job")
                    .arg(&job_path)
                    .env("REDIS_HOST", &host)
                    .env("REDIS_PORT", &port)
                    .env("CYLON_REDIS_NAMESPACE", "armada-test")
                    .env("FMI_MAX_TIMEOUT", "20000")
                    .env("FMI_NONBLOCKING", "true")
                    .env("FMI_ENABLE_PING", "false")
                    .env("ARMADA_LISTEN_PORT", free_port().to_string())
                    .env("ARMADA_ADVERTISE_HOST", "127.0.0.1")
                    .env_remove("ARMADA_JOB_RANK")
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped())
                    .spawn()
                    .unwrap()
            })
            .collect();
        children.into_iter().map(|c| c.wait_with_output().unwrap()).collect()
    }
}

fn values_of(rank: u32) -> Vec<i64> {
    (0..=rank as i64).map(|i| rank as i64 * 100 + i).collect()
}

fn data_world(size: u32) -> World {
    let world = World::new(size);
    for r in 0..size {
        write_ipc(&world.input(r), &int_batch(values_of(r)));
    }
    world
}

fn every_rank(size: u32) -> Vec<i64> {
    (0..size).flat_map(values_of).collect()
}

#[test]
#[ignore = "requires Redis at CYLON_TEST_REDIS_HOST"]
fn allgather_concatenates_in_rank_order() {
    for &n in WORLD_SIZES {
        let world = data_world(n);
        world.run("allgather", "allgather", json!({}));
        for r in 0..n {
            assert_eq!(ints(&read_ipc(&world.output(r))), every_rank(n), "N={n} rank {r}");
        }
    }
}

#[test]
#[ignore = "requires Redis at CYLON_TEST_REDIS_HOST"]
fn broadcast_every_rank_gets_root_table() {
    for &n in WORLD_SIZES {
        let world = data_world(n);
        let root = n - 1;
        world.run("broadcast", "broadcast", json!({"root": root}));
        for r in 0..n {
            assert_eq!(ints(&read_ipc(&world.output(r))), values_of(root), "N={n} rank {r}");
        }
    }
}

#[test]
#[ignore = "requires Redis at CYLON_TEST_REDIS_HOST"]
fn gather_root_gets_all_non_root_gets_empty() {
    for &n in WORLD_SIZES {
        let world = data_world(n);
        world.run("gather", "gather", json!({"root": 0}));
        assert_eq!(ints(&read_ipc(&world.output(0))), every_rank(n), "N={n} root");
        for r in 1..n {
            let out = read_ipc(&world.output(r));
            assert_eq!(out.num_rows(), 0, "N={n} rank {r}");
            assert_eq!(out.schema(), int_batch(vec![]).schema());
        }
    }
}

#[test]
#[ignore = "requires Redis at CYLON_TEST_REDIS_HOST"]
fn allreduce_sums_int64_column() {
    for &n in WORLD_SIZES {
        let world = World::new(n);
        for r in 0..n {
            write_ipc(&world.input(r), &int_batch(vec![r as i64, r as i64]));
        }
        world.run("allreduce", "allreduce", json!({"reduce_op": "sum"}));
        let sum: i64 = (0..n as i64).sum();
        for r in 0..n {
            assert_eq!(ints(&read_ipc(&world.output(r))), vec![sum, sum], "N={n} rank {r}");
        }
    }
}

#[test]
#[ignore = "requires Redis at CYLON_TEST_REDIS_HOST"]
fn all_to_all_rank_j_receives_slice_j_from_everyone() {
    for &n in WORLD_SIZES {
        let world = World::new(n);
        for r in 0..n {
            let values = (0..n).map(|j| (r * 10 + j) as i64).collect();
            write_ipc(&world.input(r), &int_batch(values));
        }
        world.run("all_to_all", "all_to_all", json!({}));
        for j in 0..n {
            let expected: Vec<i64> = (0..n).map(|r| (r * 10 + j) as i64).collect();
            assert_eq!(ints(&read_ipc(&world.output(j))), expected, "N={n} rank {j}");
        }
    }
}

#[test]
#[ignore = "requires Redis at CYLON_TEST_REDIS_HOST"]
fn context_allgather_every_rank_has_union() {
    for &n in WORLD_SIZES {
        let world = World::new(n);
        for r in 0..n {
            let mut table = ContextTable::new(4).unwrap();
            let mut embedding = [0.0f32; 4];
            embedding[(r % 4) as usize] = 1.0;
            table.put(&format!("k{r}"), &embedding, ContextMetadata::default()).unwrap();
            write_ipc(&world.input(r), &table.batch().clone());
        }
        world.run("context_allgather", "context_allgather", json!({}));
        for r in 0..n {
            let mut table = ContextTable::from_record_batch(read_ipc(&world.output(r))).unwrap();
            assert_eq!(table.len(), n as usize, "N={n} rank {r}");
            for k in 0..n {
                assert!(table.get(&format!("k{k}")).is_some(), "N={n} rank {r} lacks k{k}");
            }
        }
    }
}

#[test]
#[ignore = "requires Redis at CYLON_TEST_REDIS_HOST"]
fn distributed_records_report_bytes_moved() {
    for &n in WORLD_SIZES {
        let world = data_world(n);
        world.run("bytes", "allgather", json!({}));
        for r in 0..n {
            let timing = world.timing(r);
            assert_eq!(timing["rank"], json!(r));
            assert_eq!(timing["distributed"], json!(n > 1), "N={n} rank {r}");
            if n > 1 {
                assert!(timing["bytes_out"].as_u64().unwrap() > 0, "N={n} rank {r}: {timing}");
                assert!(timing["bytes_in"].as_u64().unwrap() > 0, "N={n} rank {r}: {timing}");
            }
        }
    }
}

fn slice_lengths(rows: usize, parts: usize) -> Vec<usize> {
    (0..parts).map(|j| rows / parts + usize::from(j < rows % parts)).collect()
}

#[test]
#[ignore = "requires Redis at CYLON_TEST_REDIS_HOST"]
fn scatter_rank_k_gets_slice_k() {
    for &n in WORLD_SIZES {
        let world = World::new(n);
        let root = n - 1;
        let rows = 2 * n as usize + 1;
        let all: Vec<i64> = (0..rows as i64).collect();
        for r in 0..n {
            let input = if r == root { all.clone() } else { vec![-1] };
            write_ipc(&world.input(r), &int_batch(input));
        }
        world.run("scatter", "scatter", json!({"root": root}));
        let mut start = 0;
        for (k, len) in slice_lengths(rows, n as usize).into_iter().enumerate() {
            assert_eq!(ints(&read_ipc(&world.output(k as u32))), all[start..start + len].to_vec(), "N={n} rank {k}");
            start += len;
        }
        let received: u64 = (0..n).filter(|r| *r != root).map(|r| world.timing(r)["bytes_in"].as_u64().unwrap()).sum();
        assert_eq!(world.timing(root)["bytes_out"].as_u64().unwrap(), received, "N={n} root bytes_out");
        if n > 1 {
            assert!(received > 0, "N={n}");
        }
    }
}

#[test]
#[ignore = "requires Redis at CYLON_TEST_REDIS_HOST"]
fn reduce_root_gets_sum_others_empty() {
    for &n in WORLD_SIZES {
        let world = World::new(n);
        let root = n - 1;
        for r in 0..n {
            write_ipc(&world.input(r), &int_batch(vec![r as i64, r as i64 + 1]));
        }
        world.run("reduce", "reduce", json!({"root": root, "reduce_op": "sum"}));
        let s: i64 = (0..n as i64).sum();
        assert_eq!(ints(&read_ipc(&world.output(root))), vec![s, s + n as i64], "N={n} root");
        for r in (0..n).filter(|r| *r != root) {
            let out = read_ipc(&world.output(r));
            assert_eq!(out.num_rows(), 0, "N={n} rank {r}");
            assert_eq!(out.schema(), int_batch(vec![]).schema());
        }
    }
}

fn nullable_batch(values: Vec<Option<i64>>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
    RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(values))]).unwrap()
}

fn assert_every_rank_fails(world: &World, test: &str, expected: &str) {
    let outputs = world.outputs(test, "reduce", json!({"root": 0, "reduce_op": "sum"}));
    for (r, out) in outputs.iter().enumerate() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{test} N={} process {r} succeeded", world.size);
        assert!(stderr.contains(expected), "{test} N={} process {r}: {stderr}", world.size);
    }
}

#[test]
#[ignore = "requires Redis at CYLON_TEST_REDIS_HOST"]
fn reduce_with_unequal_row_counts_fails_on_every_rank() {
    for &n in WORLD_SIZES.iter().filter(|n| **n > 1) {
        let world = World::new(n);
        for r in 0..n {
            write_ipc(&world.input(r), &int_batch((0..2 + r as i64).collect()));
        }
        assert_every_rank_fails(&world, "reduce_rows", "equal row counts");
    }
}

#[test]
#[ignore = "requires Redis at CYLON_TEST_REDIS_HOST"]
fn reduce_with_nulls_fails_on_every_rank() {
    for &n in WORLD_SIZES.iter().filter(|n| **n > 1) {
        let world = World::new(n);
        for r in 0..n {
            let values = if r == n - 1 { vec![Some(1), None] } else { vec![Some(1), Some(2)] };
            write_ipc(&world.input(r), &nullable_batch(values));
        }
        assert_every_rank_fails(&world, "reduce_nulls", "nulls");
    }
}
