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

use std::fmt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Op {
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

impl Op {
    pub fn as_str(self) -> &'static str {
        match self {
            Op::Barrier => "barrier",
            Op::Broadcast => "broadcast",
            Op::Scatter => "scatter",
            Op::Gather => "gather",
            Op::Allgather => "allgather",
            Op::Reduce => "reduce",
            Op::Allreduce => "allreduce",
            Op::AllToAll => "all_to_all",
            Op::ContextBroadcast => "context_broadcast",
            Op::ContextAllgather => "context_allgather",
        }
    }

    pub fn needs_root(self) -> bool {
        matches!(self, Op::Broadcast | Op::Scatter | Op::Gather | Op::Reduce | Op::ContextBroadcast)
    }

    pub fn needs_reduce_op(self) -> bool {
        matches!(self, Op::Reduce | Op::Allreduce)
    }

    pub fn needs_input(self) -> bool {
        self != Op::Barrier
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Channel {
    DirectRedis,
    Redis,
    Direct,
    Ucc,
    Mpi,
}

impl fmt::Display for Channel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Channel::DirectRedis => "direct Redis communicator",
            Channel::Redis => "Redis mailbox channel",
            Channel::Direct => "rendezvous NAT-traversal communicator",
            Channel::Ucc => "UCC communicator",
            Channel::Mpi => "MPI communicator",
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReduceOp {
    Sum,
    Min,
    Max,
    Prod,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    pub op: Op,
    pub channel: Channel,
    pub comm_name: String,
    pub world_size: u32,
    #[serde(default)]
    pub rank: Option<u32>,
    #[serde(default)]
    pub root: Option<u32>,
    #[serde(default)]
    pub input: Option<PathBuf>,
    #[serde(default)]
    pub reduce_op: Option<ReduceOp>,
    pub output: PathBuf,
    pub timing_output: PathBuf,
}

const FIELDS: &[&str] = &[
    "op",
    "channel",
    "comm_name",
    "world_size",
    "rank",
    "root",
    "input",
    "reduce_op",
    "output",
    "timing_output",
];
const NUMERIC_FIELDS: &[&str] = &["world_size", "rank", "root"];

/// The job file merged with `ARMADA_JOB_<FIELD>` overrides, before typing.
pub fn load_raw(path: &Path, env: &dyn Fn(&str) -> Option<String>) -> Result<Map<String, Value>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read job file {}: {e}", path.display()))?;
    let mut map: Map<String, Value> = match serde_json::from_str(&text) {
        Ok(Value::Object(m)) => m,
        Ok(_) => return Err(format!("job file {} must hold a JSON object", path.display())),
        Err(e) => return Err(format!("job file {} is not valid JSON: {e}", path.display())),
    };
    for field in FIELDS {
        let var = format!("ARMADA_JOB_{}", field.to_ascii_uppercase());
        if let Some(raw) = env(&var) {
            let value = if NUMERIC_FIELDS.contains(field) {
                Value::from(
                    raw.parse::<u32>()
                        .map_err(|_| format!("{var}={raw:?} is not a non-negative integer"))?,
                )
            } else {
                Value::from(raw)
            };
            map.insert(field.to_string(), value);
        }
    }
    Ok(map)
}

pub fn from_raw(map: Map<String, Value>) -> Result<Job, String> {
    serde_json::from_value(Value::Object(map)).map_err(|e| format!("invalid job: {e}"))
}

impl Job {
    pub fn validate(&self) -> Result<(), String> {
        if self.comm_name.trim().is_empty() {
            return Err("comm_name must be non-empty and unique per run".into());
        }
        if self.world_size == 0 {
            return Err("world_size must be at least 1".into());
        }
        if let Some(rank) = self.rank {
            if rank >= self.world_size {
                return Err(format!("rank {rank} is outside world_size {}", self.world_size));
            }
        }
        if self.op.needs_root() {
            match self.root {
                None => return Err(format!("{} requires root", self.op.as_str())),
                Some(root) if root >= self.world_size => {
                    return Err(format!("root {root} is outside world_size {}", self.world_size))
                }
                _ => {}
            }
        }
        if self.op.needs_reduce_op() && self.reduce_op.is_none() {
            return Err(format!("{} requires reduce_op (sum, min, max or prod)", self.op.as_str()));
        }
        if self.op.needs_input() && self.input.is_none() {
            return Err(format!("{} requires input", self.op.as_str()));
        }
        Ok(())
    }
}

/// Replace every `{rank}` in `path` with `rank`.
pub fn for_rank(path: &Path, rank: u32) -> PathBuf {
    PathBuf::from(path.to_string_lossy().replace("{rank}", &rank.to_string()))
}