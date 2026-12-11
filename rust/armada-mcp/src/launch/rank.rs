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
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use serde::Serialize;
use serde_json::Value;
use tokio::io::AsyncReadExt;
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, watch};

const STDERR_TAIL_BYTES: usize = 4096;

/// One world size of one run: a job file per launched process.
#[derive(Debug, Clone)]
pub struct RunSpec {
    pub run_dir: PathBuf,
    pub comm_name: String,
    pub world_size: u32,
    pub jobs: Vec<PathBuf>,
    pub env: BTreeMap<String, String>,
    pub timeout: Duration,
}

/// `launch_index` is the process's launch order; Redis may assign it a different Cylon rank.
#[derive(Debug, Clone, Serialize)]
pub struct RankOutcome {
    pub launch_index: u32,
    pub exit_code: Option<i32>,
    pub stderr_json: Option<Value>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub stderr_tail: String,
    pub killed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunOutcome {
    pub ranks: Vec<RankOutcome>,
    pub timed_out: bool,
}

impl RunOutcome {
    pub fn succeeded(&self) -> bool {
        !self.timed_out && self.ranks.iter().all(|r| r.exit_code == Some(0))
    }

    /// Ranks still running when the run was stopped.
    pub fn alive(&self) -> Vec<u32> {
        self.ranks.iter().filter(|r| r.killed).map(|r| r.launch_index).collect()
    }
}

#[async_trait]
pub trait RankLauncher: Send + Sync {
    async fn launch(&self, run: &RunSpec) -> RunOutcome;
}

/// Spawns `rank_bin --job <file>` per rank on this machine.
pub struct LocalRankLauncher {
    pub rank_bin: PathBuf,
}

fn listen_ports(n: usize) -> std::io::Result<Vec<u16>> {
    let listeners = (0..n).map(|_| TcpListener::bind("127.0.0.1:0")).collect::<Result<Vec<_>, _>>()?;
    listeners.iter().map(|l| l.local_addr().map(|a| a.port())).collect()
}

fn failed_to_start(launch_index: u32, reason: String) -> RankOutcome {
    RankOutcome { launch_index, exit_code: None, stderr_json: None, stderr_tail: reason, killed: false }
}

#[async_trait]
impl RankLauncher for LocalRankLauncher {
    async fn launch(&self, run: &RunSpec) -> RunOutcome {
        let ports = match listen_ports(run.jobs.len()) {
            Ok(ports) => ports,
            Err(e) => {
                let ranks = (0..run.jobs.len() as u32)
                    .map(|i| failed_to_start(i, format!("cannot reserve a listen port: {e}")))
                    .collect();
                return RunOutcome { ranks, timed_out: false };
            }
        };
        let (kill_tx, kill_rx) = watch::channel(false);
        let (done_tx, mut done_rx) = mpsc::unbounded_channel::<bool>();
        let mut tasks = Vec::new();
        let mut outcomes = Vec::new();
        for (i, job) in run.jobs.iter().enumerate() {
            let index = i as u32;
            let mut cmd = Command::new(&self.rank_bin);
            cmd.arg("--job")
                .arg(job)
                .envs(&run.env)
                .env("ARMADA_LAUNCH_INDEX", index.to_string())
                .env("ARMADA_LISTEN_PORT", ports[i].to_string())
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            match cmd.spawn() {
                Ok(child) => tasks.push(tokio::spawn(watch_rank(index, child, kill_rx.clone(), done_tx.clone()))),
                Err(e) => {
                    outcomes.push(failed_to_start(index, format!("cannot start {}: {e}", self.rank_bin.display())));
                    let _ = kill_tx.send(true);
                }
            }
        }
        drop(done_tx);
        let mut timed_out = false;
        if outcomes.is_empty() {
            let deadline = tokio::time::Instant::now() + run.timeout;
            let mut finished = 0;
            while finished < tasks.len() {
                match tokio::time::timeout_at(deadline, done_rx.recv()).await {
                    Ok(Some(true)) => finished += 1,
                    Ok(Some(false)) | Ok(None) => break,
                    Err(_) => {
                        timed_out = true;
                        break;
                    }
                }
            }
        }
        let _ = kill_tx.send(true);
        for task in tasks {
            match task.await {
                Ok(outcome) => outcomes.push(outcome),
                Err(e) => outcomes.push(failed_to_start(u32::MAX, format!("rank watcher panicked: {e}"))),
            }
        }
        outcomes.sort_by_key(|o| o.launch_index);
        RunOutcome { ranks: outcomes, timed_out }
    }
}

async fn watch_rank(
    launch_index: u32,
    mut child: Child,
    mut kill: watch::Receiver<bool>,
    done: mpsc::UnboundedSender<bool>,
) -> RankOutcome {
    let mut stderr = child.stderr.take();
    let reader = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(s) = stderr.as_mut() {
            let _ = s.read_to_end(&mut buf).await;
        }
        buf
    });
    let (exit_code, killed) = tokio::select! {
        status = child.wait() => {
            let code = status.ok().and_then(|s| s.code());
            let _ = done.send(code == Some(0));
            (code, false)
        }
        _ = async { kill.wait_for(|k| *k).await.map(|_| ()) } => {
            let _ = child.kill().await;
            (None, true)
        }
    };
    let bytes = reader.await.unwrap_or_default();
    let text = String::from_utf8_lossy(&bytes);
    let stderr_json = text
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .and_then(|l| serde_json::from_str::<Value>(l).ok())
        .filter(Value::is_object);
    let stderr_tail = if stderr_json.is_some() {
        String::new()
    } else {
        let start = text.len().saturating_sub(STDERR_TAIL_BYTES);
        let start = (start..text.len()).find(|i| text.is_char_boundary(*i)).unwrap_or(text.len());
        text[start..].to_string()
    };
    RankOutcome { launch_index, exit_code, stderr_json, stderr_tail, killed }
}
