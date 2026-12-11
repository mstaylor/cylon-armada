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

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use arrow::ipc::reader::FileReader;
use chrono::{SecondsFormat, Utc};
use cylon_armada::schema_json::try_schema_to_json;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::CallToolResult;
use rmcp::{tool, tool_router};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::launch::rank::{RunOutcome, RunSpec};
use crate::launch::redis_keys::{delete_run_keys, Cleanup};
use crate::payload::{Payload, PayloadArg};
use crate::resources::file_uri;
use crate::runs::{comm_name, git_head, new_run_id, validate_experiment, validate_world_sizes};
use crate::server::{reply, ArmadaServer, ToolError};

const PREVIEW_ROWS: usize = 10;
const PREVIEW_LIST_ITEMS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OpArg {
    Barrier,
    Broadcast,
    Scatter,
    Gather,
    Allgather,
    Reduce,
    Allreduce,
    AllToAll,
    ContextBroadcast,
    ContextAllgather,
}

impl OpArg {
    fn needs_root(self) -> bool {
        matches!(self, OpArg::Broadcast | OpArg::Scatter | OpArg::Gather | OpArg::Reduce | OpArg::ContextBroadcast)
    }

    fn needs_reduce_op(self) -> bool {
        matches!(self, OpArg::Reduce | OpArg::Allreduce)
    }

    fn needs_input(self) -> bool {
        self != OpArg::Barrier
    }
}

/// direct-redis is the direct Redis communicator, redis the Redis mailbox channel, direct the rendezvous NAT-traversal communicator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum ChannelArg {
    DirectRedis,
    Redis,
    Direct,
    Ucc,
    Mpi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReduceOpArg {
    Sum,
    Min,
    Max,
    Prod,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunCollectiveArgs {
    pub op: OpArg,
    pub channel: ChannelArg,
    /// Must include 1 and 2; each world size runs as its own communicator.
    pub world_sizes: Vec<u32>,
    /// Required for every op except barrier.
    pub payload: Option<PayloadArg>,
    pub root: Option<u32>,
    pub reduce_op: Option<ReduceOpArg>,
    /// Results go to <results_root>/local/<experiment>/<run_id>/.
    pub experiment: String,
}

/// The `armada-rank` job file.
#[derive(Debug, Serialize)]
struct JobFile<'a> {
    op: OpArg,
    channel: ChannelArg,
    comm_name: &'a str,
    world_size: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    rank: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    root: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reduce_op: Option<ReduceOpArg>,
    output: PathBuf,
    timing_output: PathBuf,
}

struct WorldResult {
    entry: Value,
    failure: Option<String>,
    cleanup: Cleanup,
}

fn validate_op(args: &RunCollectiveArgs) -> Result<(), ToolError> {
    let op = serde_json::to_value(args.op).unwrap_or_default();
    let smallest = args.world_sizes.iter().min().copied().unwrap_or(1);
    match (args.op.needs_root(), args.root) {
        (true, None) => return Err(ToolError::Invalid(format!("{op} requires root"))),
        (true, Some(root)) if root >= smallest => {
            return Err(ToolError::Invalid(format!("root {root} is outside the smallest world size {smallest}")))
        }
        (false, Some(_)) => return Err(ToolError::Invalid(format!("{op} takes no root"))),
        _ => {}
    }
    match (args.op.needs_reduce_op(), args.reduce_op) {
        (true, None) => return Err(ToolError::Invalid(format!("{op} requires reduce_op (sum, min, max or prod)"))),
        (false, Some(_)) => return Err(ToolError::Invalid(format!("{op} takes no reduce_op"))),
        _ => {}
    }
    match (args.op.needs_input(), &args.payload) {
        (true, None) => Err(ToolError::Invalid(format!("{op} requires a payload (files or generate)"))),
        (false, Some(_)) => Err(ToolError::Invalid(format!("{op} takes no payload"))),
        _ => Ok(()),
    }
}

fn io(path: &Path, e: impl std::fmt::Display) -> ToolError {
    ToolError::Io(format!("{}: {e}", path.display()))
}

fn rank_number(path: &Path, ext: &str) -> Option<u32> {
    path.file_name()?.to_str()?.strip_prefix("rank")?.strip_suffix(ext)?.parse().ok()
}

fn rank_files(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut files: Vec<(u32, PathBuf)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter_map(|p| rank_number(&p, ext).map(|n| (n, p)))
        .collect();
    files.sort();
    files.into_iter().map(|(_, p)| p).collect()
}

fn truncate_lists(v: Value) -> Value {
    match v {
        Value::Array(items) if items.len() > PREVIEW_LIST_ITEMS => {
            let mut kept: Vec<Value> = items.into_iter().take(PREVIEW_LIST_ITEMS).map(truncate_lists).collect();
            kept.push(json!("…"));
            Value::Array(kept)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(truncate_lists).collect()),
        Value::Object(map) => Value::Object(map.into_iter().map(|(k, v)| (k, truncate_lists(v))).collect()),
        other => other,
    }
}

fn preview(path: &Path) -> Result<Value, ToolError> {
    let reader = FileReader::try_new(File::open(path).map_err(|e| io(path, e))?, None).map_err(|e| io(path, e))?;
    let schema = reader.schema();
    let batches = reader.collect::<Result<Vec<_>, _>>().map_err(|e| io(path, e))?;
    let batch = arrow::compute::concat_batches(&schema, &batches).map_err(|e| io(path, e))?;
    let shown = batch.slice(0, batch.num_rows().min(PREVIEW_ROWS));
    let mut writer = arrow::json::ArrayWriter::new(Vec::new());
    writer.write(&shown).map_err(|e| io(path, e))?;
    writer.finish().map_err(|e| io(path, e))?;
    let buf = writer.into_inner();
    let rows: Value = if buf.is_empty() { json!([]) } else { serde_json::from_slice(&buf).map_err(|e| io(path, e))? };
    let rows = Value::Array(
        rows.as_array().cloned().unwrap_or_default().into_iter().map(|row| match row {
            Value::Object(map) => Value::Object(map.into_iter().map(|(k, v)| (k, truncate_lists(v))).collect()),
            other => other,
        }).collect(),
    );
    let schema_json = try_schema_to_json(&schema).unwrap_or_else(|_| json!(schema.to_string()));
    Ok(json!({"schema": schema_json, "num_rows": batch.num_rows(), "rows": rows}))
}

fn merge_timing(wdir: &Path) -> Result<Value, ToolError> {
    let mut lines = String::new();
    let mut walls = Vec::new();
    let mut distributed = false;
    for file in rank_files(&wdir.join("timing"), ".json") {
        let text = std::fs::read_to_string(&file).map_err(|e| io(&file, e))?;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let record: Value = serde_json::from_str(line).map_err(|e| io(&file, e))?;
            walls.extend(record["wall_ms"].as_f64());
            distributed |= record["distributed"].as_bool().unwrap_or(false);
            lines.push_str(line.trim());
            lines.push('\n');
        }
    }
    let target = wdir.join("timing.jsonl");
    std::fs::write(&target, lines).map_err(|e| io(&target, e))?;
    let summary = if walls.is_empty() {
        Value::Null
    } else {
        let min = walls.iter().copied().fold(f64::INFINITY, f64::min);
        let max = walls.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        json!({"min_ms": min, "max_ms": max, "mean_ms": walls.iter().sum::<f64>() / walls.len() as f64})
    };
    Ok(json!({"summary": summary, "distributed": distributed}))
}

fn failure_text(world_size: u32, outcome: &RunOutcome, timeout_s: u64) -> String {
    if outcome.timed_out {
        return format!(
            "world size {world_size} did not finish within ARMADA_RANK_TIMEOUT_S={timeout_s}; ranks still alive at launch indices {:?} were killed",
            outcome.alive()
        );
    }
    let reasons: Vec<String> = outcome
        .ranks
        .iter()
        .filter(|r| !r.killed && r.exit_code != Some(0))
        .map(|r| {
            let why = r
                .stderr_json
                .as_ref()
                .and_then(|j| j["error"].as_str().map(str::to_string))
                .unwrap_or_else(|| r.stderr_tail.trim().to_string());
            format!("launch index {} exited with {:?}: {why}", r.launch_index, r.exit_code)
        })
        .collect();
    format!(
        "world size {world_size} failed: {}; the other ranks were killed",
        reasons.join("; ")
    )
}

fn cleanup_json(cleanups: &[(u32, Cleanup)]) -> Value {
    let mut deleted = 0u64;
    let mut notes = serde_json::Map::new();
    for (n, c) in cleanups {
        match c {
            Cleanup::Deleted(k) => deleted += k,
            Cleanup::Skipped(why) => {
                notes.insert(format!("w{n}"), json!({"skipped": why}));
            }
            Cleanup::Failed(why) => {
                notes.insert(format!("w{n}"), json!({"error": why}));
            }
        }
    }
    json!({"deleted": deleted, "notes": notes})
}

impl ArmadaServer {
    async fn run_world(
        &self,
        args: &RunCollectiveArgs,
        payload: Option<&Payload>,
        run_dir: &Path,
        n: u32,
        comm: &str,
    ) -> Result<WorldResult, ToolError> {
        let wdir = run_dir.join(format!("w{n}"));
        let jobs_dir = wdir.join("jobs");
        std::fs::create_dir_all(&jobs_dir).map_err(|e| io(&jobs_dir, e))?;
        if let Some(p) = payload {
            p.materialize(n, &wdir.join("input"))?;
        }
        let mut jobs = Vec::new();
        for k in 0..n {
            let job = JobFile {
                op: args.op,
                channel: args.channel,
                comm_name: comm,
                world_size: n,
                rank: (n == 1).then_some(0),
                root: args.root,
                input: payload.map(|_| wdir.join("input").join("rank{rank}.arrow")),
                reduce_op: args.reduce_op,
                output: wdir.join("rank{rank}.arrow"),
                timing_output: wdir.join("timing").join("rank{rank}.json"),
            };
            let path = jobs_dir.join(format!("rank{k}.json"));
            let text = serde_json::to_string_pretty(&job).map_err(|e| io(&path, e))?;
            std::fs::write(&path, text).map_err(|e| io(&path, e))?;
            jobs.push(path);
        }
        let spec = RunSpec {
            run_dir: wdir.clone(),
            comm_name: comm.to_string(),
            world_size: n,
            jobs,
            env: self.cfg.passthrough_env.clone(),
            timeout: self.cfg.rank_timeout,
        };
        let outcome = self.launcher.launch(&spec).await;
        let cleanup = if n > 1 {
            delete_run_keys(&self.cfg.passthrough_env, comm, self.cfg.rank_timeout).await
        } else {
            Cleanup::Skipped("world size 1 joins no communicator".into())
        };
        if !outcome.succeeded() {
            let status = if outcome.timed_out { "timed_out" } else { "failed" };
            return Ok(WorldResult {
                entry: json!({"world_size": n, "status": status, "ranks": outcome.ranks, "alive": outcome.alive()}),
                failure: Some(failure_text(n, &outcome, self.cfg.rank_timeout.as_secs())),
                cleanup,
            });
        }
        let timing = merge_timing(&wdir)?;
        let outputs = rank_files(&wdir, ".arrow");
        let (result_uri, preview) = match outputs.first() {
            Some(first) => (json!(file_uri(first)), preview(first)?),
            None => (Value::Null, Value::Null),
        };
        let files: Vec<String> = outputs.iter().map(|p| file_uri(p)).collect();
        Ok(WorldResult {
            entry: json!({
                "world_size": n,
                "status": "ok",
                "result_uri": result_uri,
                "files": files,
                "preview": preview,
                "timing": timing["summary"],
                "distributed": timing["distributed"],
            }),
            failure: None,
            cleanup,
        })
    }

    async fn run_collective_impl(&self, args: RunCollectiveArgs) -> Result<Value, ToolError> {
        validate_experiment(&args.experiment)?;
        validate_world_sizes(&args.world_sizes, Some(self.cfg.max_local_world_size))?;
        validate_op(&args)?;
        let max_n = args.world_sizes.iter().copied().max().unwrap_or(1);
        let payload = args.payload.as_ref().map(|p| Payload::prepare(p, &self.cfg.results_root, max_n)).transpose()?;
        let run_id = new_run_id();
        let experiment_dir = self.cfg.results_root.join("local").join(&args.experiment);
        std::fs::create_dir_all(&experiment_dir).map_err(|e| io(&experiment_dir, e))?;
        let run_dir = experiment_dir.join(&run_id);
        std::fs::create_dir(&run_dir).map_err(|e| io(&run_dir, e))?;
        let started_at = Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true);
        let mut comm_names = BTreeMap::new();
        let mut results = Vec::new();
        let mut cleanups = Vec::new();
        let mut failure = None;
        for &n in &args.world_sizes {
            let comm = comm_name(&args.experiment, &run_id, n);
            comm_names.insert(n.to_string(), comm.clone());
            let world = self.run_world(&args, payload.as_ref(), &run_dir, n, &comm).await?;
            results.push(world.entry);
            cleanups.push((n, world.cleanup));
            if world.failure.is_some() {
                failure = world.failure;
                break;
            }
        }
        let sibling = self.cfg.repo_root.parent().map(|p| p.join("cylon")).unwrap_or_default();
        let (armada_head, cylon_head) = tokio::join!(git_head(&self.cfg.repo_root), git_head(&sibling));
        let mut git_errors = Vec::new();
        let armada_head = armada_head.map_err(|e| git_errors.push(e)).ok();
        let cylon_head = cylon_head.map_err(|e| git_errors.push(e)).ok();
        let record = json!({
            "run_id": run_id,
            "arguments": args,
            "comm_names": comm_names,
            "git": {"cylon_armada": armada_head, "cylon": cylon_head, "errors": git_errors},
            "started_at": started_at,
            "ended_at": Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true),
            "results": results,
            "error": failure,
            "redis_cleanup": cleanup_json(&cleanups),
        });
        let run_json = run_dir.join("run.json");
        let text = serde_json::to_string_pretty(&record).map_err(|e| io(&run_json, e))?;
        std::fs::write(&run_json, text).map_err(|e| io(&run_json, e))?;
        self.resources.register_tree(&run_dir);
        let out = json!({
            "experiment": args.experiment,
            "run_id": run_id,
            "run_dir": run_dir,
            "run_json_uri": file_uri(&run_json),
            "results": results,
        });
        match failure {
            None => Ok(out),
            Some(error) => {
                let mut report = out;
                report["error"] = json!(error);
                Err(ToolError::RunFailed(report.to_string()))
            }
        }
    }
}

#[tool_router(router = collective_router, vis = "pub(crate)")]
impl ArmadaServer {
    #[tool(
        description = "Run one collective locally with armada-rank processes at each world size (must include 1 and 2). \
                       Channels: direct-redis is the direct Redis communicator, redis the Redis mailbox channel, \
                       direct the rendezvous NAT-traversal communicator. Returns, per world size, the result file URI, \
                       a preview of the first 10 rows and a timing summary. Timing is diagnostic, not a measurement."
    )]
    async fn run_collective(&self, Parameters(args): Parameters<RunCollectiveArgs>) -> CallToolResult {
        reply(self.run_collective_impl(args).await)
    }
}
