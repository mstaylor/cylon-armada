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

//! Stand-in for `armada-rank` in launcher tests. `FAKE_RANK_MODE` is `ok`, `fail_rank_1` or `hang`.

use std::fs::File;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::FileWriter;
use serde_json::{json, Value};

fn for_rank(path: &str, rank: u64) -> PathBuf {
    PathBuf::from(path.replace("{rank}", &rank.to_string()))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let job_path = match args.as_slice() {
        [_, flag, path] if flag == "--job" => path.clone(),
        _ => {
            eprintln!("{}", json!({"error": "usage: fake-rank --job <path>"}));
            return ExitCode::from(1);
        }
    };
    let job: Value = serde_json::from_str(&std::fs::read_to_string(&job_path).unwrap()).unwrap();
    let index: u64 = std::env::var("ARMADA_LAUNCH_INDEX").unwrap().parse().unwrap();
    let rank = job["rank"].as_u64().unwrap_or(index);
    let mode = std::env::var("FAKE_RANK_MODE").unwrap();
    match mode.as_str() {
        "ok" => {}
        "fail_rank_1" if rank == 1 => {
            eprintln!("{}", json!({"rank": rank, "comm_name": job["comm_name"], "error": "fake rank 1 failed"}));
            return ExitCode::from(1);
        }
        "fail_rank_1" if job["world_size"].as_u64() > Some(1) => std::thread::sleep(Duration::from_secs(120)),
        "fail_rank_1" => {}
        "hang" => std::thread::sleep(Duration::from_secs(600)),
        other => panic!("unknown FAKE_RANK_MODE {other}"),
    }
    if let Some(input) = job["input"].as_str() {
        let reader = FileReader::try_new(File::open(for_rank(input, rank)).unwrap(), None).unwrap();
        let schema = reader.schema();
        let output = for_rank(job["output"].as_str().unwrap(), rank);
        std::fs::create_dir_all(output.parent().unwrap()).unwrap();
        let mut writer = FileWriter::try_new(File::create(output).unwrap(), &schema).unwrap();
        for batch in reader {
            writer.write(&batch.unwrap()).unwrap();
        }
        writer.finish().unwrap();
    }
    let timing = for_rank(job["timing_output"].as_str().unwrap(), rank);
    std::fs::create_dir_all(timing.parent().unwrap()).unwrap();
    let record = json!({
        "rank": rank,
        "world_size": job["world_size"],
        "comm_name": job["comm_name"],
        "op": job["op"],
        "channel": "fake",
        "distributed": job["world_size"].as_u64() > Some(1),
        "wall_ms": 1.0 + rank as f64,
        "setup_ms": 0.5,
        "bytes_in": 0,
        "bytes_out": 0,
        "listen_port": std::env::var("ARMADA_LISTEN_PORT").ok(),
    });
    std::fs::write(timing, format!("{record}\n")).unwrap();
    ExitCode::SUCCESS
}
