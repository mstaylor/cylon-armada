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
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Serialize;
use serde_json::{Map, Value};

use crate::config::ServerConfig;
use crate::runs::{validate_experiment, validate_world_sizes};
use crate::server::ToolError;

/// An argument vector, never a shell string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CommandSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub cwd: PathBuf,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Estimate {
    pub executions: Option<u64>,
    pub worker_invocations: Option<u64>,
    pub notes: Vec<String>,
}

pub trait WorkflowLauncher: Send + Sync {
    fn name(&self) -> &'static str;
    /// Results platform folder: aws, local or rivanna.
    fn platform(&self) -> &'static str;
    fn build_args(&self, args: &Value) -> Result<CommandSpec, ToolError>;
    fn dry_run_args(&self, args: &Value) -> Result<Option<CommandSpec>, ToolError>;
    fn estimate(&self, args: &Value) -> Estimate;
    fn touches_aws(&self) -> bool;
}

#[derive(Debug, Clone)]
pub enum PythonEntry {
    Script(PathBuf),
    Module(String),
}

/// Where each driver lives; tests point these at fakes.
#[derive(Debug, Clone)]
pub struct Scripts {
    pub cloud_sweep: PathBuf,
    pub local_runner: PathBuf,
    pub rivanna_expb: PathBuf,
    pub results_pipeline: PythonEntry,
}

impl Scripts {
    pub fn standard(repo_root: &Path) -> Self {
        let target = repo_root.join("target");
        Self {
            cloud_sweep: target.join("aws/scripts/experiment/cloud_sweep.py"),
            local_runner: target.join("shared/scripts/experiment/runner.py"),
            rivanna_expb: target.join("rivanna/scripts/sweep_exp_b_collectives.sh"),
            results_pipeline: PythonEntry::Module("results.pipeline".into()),
        }
    }
}

#[derive(Debug, Clone)]
struct Python {
    conda_exe: PathBuf,
    conda_env: String,
    env: BTreeMap<String, String>,
}

impl Python {
    fn command(&self, entry: &PythonEntry, cwd: &Path, flags: Vec<String>) -> CommandSpec {
        let mut args = vec!["run".into(), "-n".into(), self.conda_env.clone(), "--no-capture-output".into(), "python".into()];
        match entry {
            PythonEntry::Script(path) => args.push(path.to_string_lossy().into()),
            PythonEntry::Module(module) => {
                args.push("-m".into());
                args.push(module.clone());
            }
        }
        args.extend(flags);
        CommandSpec { program: self.conda_exe.clone(), args, env: self.env.clone(), cwd: cwd.to_path_buf() }
    }
}

/// Typed access to a driver's argument object, collecting every missing key.
struct Args<'a> {
    map: &'a Map<String, Value>,
    driver: &'static str,
}

impl<'a> Args<'a> {
    fn new(v: &'a Value, driver: &'static str) -> Result<Self, ToolError> {
        v.as_object()
            .map(|map| Args { map, driver })
            .ok_or_else(|| ToolError::Invalid(format!("{driver} args must be a JSON object")))
    }

    fn require(&self, keys: &[&str]) -> Result<(), ToolError> {
        let missing: Vec<&str> = keys.iter().copied().filter(|k| !self.map.contains_key(*k)).collect();
        if missing.is_empty() {
            Ok(())
        } else {
            Err(ToolError::Invalid(format!(
                "{} needs every argument it would otherwise default; missing: {}",
                self.driver,
                missing.join(", ")
            )))
        }
    }

    fn only(&self, allowed: &[&str]) -> Result<(), ToolError> {
        let unknown: Vec<&str> = self.map.keys().map(String::as_str).filter(|k| !allowed.contains(k)).collect();
        if unknown.is_empty() {
            Ok(())
        } else {
            Err(ToolError::Invalid(format!(
                "{} does not take: {}; it takes {}",
                self.driver,
                unknown.join(", "),
                allowed.join(", ")
            )))
        }
    }

    fn bad(&self, key: &str, expected: &str) -> ToolError {
        ToolError::Invalid(format!("{} argument {key} must be {expected}", self.driver))
    }

    fn string(&self, key: &str) -> Result<String, ToolError> {
        self.map
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .ok_or_else(|| self.bad(key, "a non-empty string"))
    }

    fn positive(&self, key: &str) -> Result<u64, ToolError> {
        self.map.get(key).and_then(Value::as_u64).filter(|v| *v > 0).ok_or_else(|| self.bad(key, "a positive integer"))
    }

    fn list<T>(&self, key: &str, expected: &str, item: impl Fn(&Value) -> Option<T>) -> Result<Vec<T>, ToolError> {
        let items = self.map.get(key).and_then(Value::as_array).filter(|a| !a.is_empty());
        items
            .and_then(|a| a.iter().map(&item).collect::<Option<Vec<T>>>())
            .ok_or_else(|| self.bad(key, &format!("a non-empty list of {expected}")))
    }

    fn non_negative(&self, key: &str) -> Result<u64, ToolError> {
        self.map.get(key).and_then(Value::as_u64).ok_or_else(|| self.bad(key, "a non-negative integer"))
    }

    fn one_of(&self, key: &str, allowed: &[&str]) -> Result<String, ToolError> {
        let value = self.string(key)?;
        if allowed.contains(&value.as_str()) {
            Ok(value)
        } else {
            Err(self.bad(key, &format!("one of {}", allowed.join(", "))))
        }
    }

    fn positives(&self, key: &str) -> Result<Vec<u64>, ToolError> {
        self.list(key, "positive integers", |v| v.as_u64().filter(|n| *n > 0))
    }

    fn strings(&self, key: &str) -> Result<Vec<String>, ToolError> {
        self.list(key, "strings", |v| v.as_str().map(str::to_string))
    }

    fn world_sizes(&self) -> Result<Vec<u64>, ToolError> {
        let sizes = self.positives("world_sizes")?;
        let narrow: Vec<u32> = sizes.iter().map(|n| u32::try_from(*n).unwrap_or(u32::MAX)).collect();
        validate_world_sizes(&narrow, None)?;
        Ok(sizes)
    }

    fn experiment(&self) -> Result<String, ToolError> {
        let name = self.string("experiment")?;
        validate_experiment(&name)?;
        Ok(name)
    }
}

fn flag(out: &mut Vec<String>, name: &str, values: impl IntoIterator<Item = impl ToString>) {
    out.push(name.into());
    out.extend(values.into_iter().map(|v| v.to_string()));
}

/// The Fargate entry of `WORKFLOW_NAMES` in cloud_sweep.py.
pub const FARGATE_ARCHS: &[&str] = &["ecs-fargate"];
/// `WORKFLOW_NAMES` keys in cloud_sweep.py.
pub const WORKFLOW_ARCHS: &[&str] = &["lambda-python", "lambda-nodejs", "ecs-fargate", "ecs-ec2-cpu", "ecs-ec2-gpu"];
const UCX_FAMILY: &[&str] = &["ucc", "ucx"];
const FARGATE_UCX: &str =
    "UCX and UCC cannot run on Fargate; use the direct Redis communicator or run the UCX comparison on Rivanna or EC2";

const CLOUD_COMMON: &[&str] = &[
    "experiment", "account_id", "region", "results_bucket", "arch", "world_sizes", "runs", "max_parallel",
    "poll_interval", "timeout",
];
const CLOUD_WORKFLOW: &[&str] = &["scenario", "scaling", "task_count", "context_backend", "fmi_channel"];
const CLOUD_COLLECTIVES: &[&str] = &["collectives", "msg_sizes", "channel", "warmup", "reps", "collectives_prefix"];

pub struct CloudSweep {
    python: Python,
    script: PathBuf,
    cwd: PathBuf,
}

impl CloudSweep {
    fn keys(arch: &str) -> Vec<&'static str> {
        let extra = if arch == "collectives" { CLOUD_COLLECTIVES } else { CLOUD_WORKFLOW };
        CLOUD_COMMON.iter().chain(extra).copied().collect()
    }
}

impl WorkflowLauncher for CloudSweep {
    fn name(&self) -> &'static str {
        "cloud-sweep"
    }

    fn platform(&self) -> &'static str {
        "aws"
    }

    fn build_args(&self, v: &Value) -> Result<CommandSpec, ToolError> {
        let a = Args::new(v, self.name())?;
        let arch = a.map.get("arch").and_then(Value::as_str).unwrap_or_default();
        if FARGATE_ARCHS.contains(&arch) {
            let ucx = ["channel", "fmi_channel"]
                .iter()
                .filter_map(|k| a.map.get(*k).and_then(Value::as_str))
                .any(|c| UCX_FAMILY.contains(&c.to_ascii_lowercase().as_str()));
            if ucx {
                return Err(ToolError::Invalid(FARGATE_UCX.into()));
            }
        }
        if a.map.get("scenario").and_then(Value::as_str) == Some("all") {
            return Err(ToolError::Invalid(
                "cloud-sweep scenario \"all\" is not accepted; plan one scenario so the estimate is exact".into(),
            ));
        }
        if a.map.contains_key("arch") && arch != "collectives" && !WORKFLOW_ARCHS.contains(&arch) {
            return Err(ToolError::Invalid(format!(
                "cloud-sweep arch {arch:?} is not planned here; use one of {} or collectives",
                WORKFLOW_ARCHS.join(", ")
            )));
        }
        let keys = Self::keys(arch);
        a.require(&keys)?;
        a.only(&keys)?;
        a.experiment()?;
        let mut flags = Vec::new();
        flag(&mut flags, "--account-id", [a.string("account_id")?]);
        flag(&mut flags, "--region", [a.string("region")?]);
        flag(&mut flags, "--results-bucket", [a.string("results_bucket")?]);
        flag(&mut flags, "--arch", [arch]);
        flag(&mut flags, "--world-sizes", a.world_sizes()?);
        flag(&mut flags, "--runs", [a.positive("runs")?]);
        flag(&mut flags, "--max-parallel", [a.positive("max_parallel")?]);
        flag(&mut flags, "--poll-interval", [a.positive("poll_interval")?]);
        flag(&mut flags, "--timeout", [a.positive("timeout")?]);
        if arch == "collectives" {
            flag(&mut flags, "--collectives", a.strings("collectives")?);
            flag(&mut flags, "--msg-sizes", a.positives("msg_sizes")?);
            flag(&mut flags, "--channel", [a.string("channel")?]);
            flag(&mut flags, "--warmup", [a.positive("warmup")?]);
            flag(&mut flags, "--reps", [a.positive("reps")?]);
            flag(&mut flags, "--collectives-prefix", [a.string("collectives_prefix")?]);
        } else {
            flag(&mut flags, "--scenario", [a.string("scenario")?]);
            flag(&mut flags, "--scaling", a.strings("scaling")?);
            flag(&mut flags, "--task-count", [a.positive("task_count")?]);
            flag(&mut flags, "--context-backend", [a.string("context_backend")?]);
            flag(&mut flags, "--fmi-channel", [a.string("fmi_channel")?]);
        }
        Ok(self.python.command(&PythonEntry::Script(self.script.clone()), &self.cwd, flags))
    }

    fn dry_run_args(&self, v: &Value) -> Result<Option<CommandSpec>, ToolError> {
        let mut spec = self.build_args(v)?;
        spec.args.push("--dry-run".into());
        Ok(Some(spec))
    }

    fn estimate(&self, v: &Value) -> Estimate {
        let get = |k: &str| v.get(k);
        let sizes: Vec<u64> = get("world_sizes").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
        let runs = get("runs").and_then(Value::as_u64).unwrap_or(0);
        if get("arch").and_then(Value::as_str) == Some("collectives") {
            return Estimate {
                executions: Some(sizes.len() as u64),
                worker_invocations: Some(sizes.iter().sum()),
                notes: vec![format!("each execution runs {runs} warmed runs inside one Step Functions execution")],
            };
        }
        let scaling = get("scaling").and_then(Value::as_array).map(|a| a.len() as u64).unwrap_or(0);
        Estimate {
            executions: Some(sizes.len() as u64 * scaling * runs),
            worker_invocations: Some(sizes.iter().sum::<u64>() * scaling * runs),
            notes: vec!["one scenario; each execution is one Step Functions run".into()],
        }
    }

    fn touches_aws(&self) -> bool {
        true
    }
}

const LOCAL_KEYS: &[&str] =
    &["experiment", "tasks", "thresholds", "dimensions", "runs", "backends", "context_backend", "sampling", "seed"];
/// `--context-backend` choices in runner.py.
const LOCAL_CONTEXT_BACKENDS: &[&str] = &["cylon", "redis"];
/// `--sampling` choices in runner.py.
const LOCAL_SAMPLING: &[&str] = &["stratified", "sequential", "random"];

pub struct LocalRunner {
    python: Python,
    script: PathBuf,
    cwd: PathBuf,
    results_root: PathBuf,
}

impl WorkflowLauncher for LocalRunner {
    fn name(&self) -> &'static str {
        "local-runner"
    }

    fn platform(&self) -> &'static str {
        "local"
    }

    fn build_args(&self, v: &Value) -> Result<CommandSpec, ToolError> {
        let a = Args::new(v, self.name())?;
        a.require(LOCAL_KEYS)?;
        a.only(LOCAL_KEYS)?;
        let experiment = a.experiment()?;
        let thresholds = a.list("thresholds", "numbers between 0 and 1", |v| v.as_f64().filter(|t| (0.0..=1.0).contains(t)))?;
        let mut flags = Vec::new();
        flag(&mut flags, "--tasks", a.positives("tasks")?);
        flag(&mut flags, "--thresholds", thresholds);
        flag(&mut flags, "--dimensions", a.positives("dimensions")?);
        flag(&mut flags, "--runs", [a.positive("runs")?]);
        flag(&mut flags, "--backends", a.strings("backends")?);
        let context_backend = a.one_of("context_backend", LOCAL_CONTEXT_BACKENDS)?;
        flag(&mut flags, "--context-backend", [context_backend.clone()]);
        flag(&mut flags, "--sampling", [a.one_of("sampling", LOCAL_SAMPLING)?]);
        flag(&mut flags, "--seed", [a.non_negative("seed")?]);
        flag(&mut flags, "--output", [self.results_root.join("local").join(experiment).to_string_lossy()]);
        let mut spec = self.python.command(&PythonEntry::Script(self.script.clone()), &self.cwd, flags);
        spec.env.insert("CONTEXT_BACKEND".into(), context_backend);
        Ok(spec)
    }

    fn dry_run_args(&self, v: &Value) -> Result<Option<CommandSpec>, ToolError> {
        self.build_args(v).map(|_| None)
    }

    fn estimate(&self, v: &Value) -> Estimate {
        let len = |k: &str| v.get(k).and_then(Value::as_array).map(|a| a.len() as u64).unwrap_or(0);
        let runs = v.get("runs").and_then(Value::as_u64).unwrap_or(0);
        Estimate {
            executions: Some(len("tasks") * len("thresholds") * len("dimensions") * runs),
            worker_invocations: None,
            notes: vec!["runner.py calls Bedrock for embeddings and LLM responses per task; it has no dry run".into()],
        }
    }

    fn touches_aws(&self) -> bool {
        true
    }
}

const RIVANNA_KEYS: &[&str] = &[
    "experiment", "world_sizes", "sif_image", "redis_host", "redis_port", "results_dir_host", "channel", "collectives",
    "msg_sizes", "warmup", "reps", "runs",
];

pub struct RivannaExpB {
    script: PathBuf,
    env: BTreeMap<String, String>,
}

impl RivannaExpB {
    fn spec(&self, v: &Value, dry_run: bool) -> Result<CommandSpec, ToolError> {
        let a = Args::new(v, self.name())?;
        a.require(RIVANNA_KEYS)?;
        a.only(RIVANNA_KEYS)?;
        a.experiment()?;
        let mut env = self.env.clone();
        env.insert("SIF_IMAGE".into(), a.string("sif_image")?);
        env.insert("REDIS_HOST".into(), a.string("redis_host")?);
        env.insert("REDIS_PORT".into(), a.positive("redis_port")?.to_string());
        env.insert("RESULTS_DIR_HOST".into(), a.string("results_dir_host")?);
        env.insert("CHANNEL".into(), a.string("channel")?);
        env.insert("COLLECTIVES".into(), a.strings("collectives")?.join(" "));
        env.insert("MSG_SIZES".into(), a.positives("msg_sizes")?.iter().map(u64::to_string).collect::<Vec<_>>().join(" "));
        env.insert("WARMUP".into(), a.non_negative("warmup")?.to_string());
        env.insert("REPS".into(), a.positive("reps")?.to_string());
        env.insert("RUNS".into(), a.positive("runs")?.to_string());
        let mut args = vec![self.script.to_string_lossy().to_string()];
        if dry_run {
            args.push("--dry-run".into());
        }
        args.extend(a.world_sizes()?.iter().map(u64::to_string));
        let cwd = self.script.parent().map(Path::to_path_buf).unwrap_or_default();
        Ok(CommandSpec { program: PathBuf::from("bash"), args, env, cwd })
    }
}

impl WorkflowLauncher for RivannaExpB {
    fn name(&self) -> &'static str {
        "rivanna-expb"
    }

    fn platform(&self) -> &'static str {
        "rivanna"
    }

    fn build_args(&self, v: &Value) -> Result<CommandSpec, ToolError> {
        self.spec(v, false)
    }

    fn dry_run_args(&self, v: &Value) -> Result<Option<CommandSpec>, ToolError> {
        self.spec(v, true).map(Some)
    }

    fn estimate(&self, v: &Value) -> Estimate {
        let sizes: Vec<u64> =
            v.get("world_sizes").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
        Estimate {
            executions: Some(sizes.len() as u64),
            worker_invocations: Some(sizes.iter().sum()),
            notes: vec!["one sbatch job per world size; worker_invocations counts SLURM ranks".into()],
        }
    }

    fn touches_aws(&self) -> bool {
        false
    }
}

const PIPELINE_KEYS: &[&str] = &["experiment", "local_dir", "chart_format"];

pub struct ResultsPipeline {
    python: Python,
    entry: PythonEntry,
    cwd: PathBuf,
}

impl ResultsPipeline {
    pub fn cwd(&self) -> &Path {
        &self.cwd
    }
}

impl WorkflowLauncher for ResultsPipeline {
    fn name(&self) -> &'static str {
        "results-pipeline"
    }

    fn platform(&self) -> &'static str {
        "local"
    }

    fn build_args(&self, v: &Value) -> Result<CommandSpec, ToolError> {
        let a = Args::new(v, self.name())?;
        a.require(PIPELINE_KEYS)?;
        a.only(PIPELINE_KEYS)?;
        let mut flags = Vec::new();
        flag(&mut flags, "--experiment", [a.experiment()?]);
        flag(&mut flags, "--local-dir", [a.string("local_dir")?]);
        flag(&mut flags, "--chart-format", [a.string("chart_format")?]);
        Ok(self.python.command(&self.entry, &self.cwd, flags))
    }

    fn dry_run_args(&self, v: &Value) -> Result<Option<CommandSpec>, ToolError> {
        self.build_args(v).map(|_| None)
    }

    fn estimate(&self, _: &Value) -> Estimate {
        Estimate::default()
    }

    fn touches_aws(&self) -> bool {
        false
    }
}

/// Driver name to launcher.
#[derive(Clone)]
pub struct WorkflowRegistry {
    launchers: BTreeMap<&'static str, Arc<dyn WorkflowLauncher>>,
    pipeline_cwd: PathBuf,
}

impl WorkflowRegistry {
    pub fn new(cfg: &ServerConfig, scripts: Scripts) -> Self {
        let python = Python {
            conda_exe: cfg.conda_exe.clone(),
            conda_env: cfg.conda_env.clone(),
            env: cfg.passthrough_env.iter().chain(&cfg.python_env).map(|(k, v)| (k.clone(), v.clone())).collect(),
        };
        let pipeline_cwd = cfg.repo_root.join("target/shared/scripts");
        let launchers: Vec<Arc<dyn WorkflowLauncher>> = vec![
            Arc::new(CloudSweep { python: python.clone(), script: scripts.cloud_sweep, cwd: cfg.repo_root.clone() }),
            Arc::new(LocalRunner {
                python: python.clone(),
                script: scripts.local_runner,
                cwd: cfg.repo_root.clone(),
                results_root: cfg.results_root.clone(),
            }),
            Arc::new(RivannaExpB { script: scripts.rivanna_expb, env: cfg.passthrough_env.clone() }),
            Arc::new(ResultsPipeline { python, entry: scripts.results_pipeline, cwd: pipeline_cwd.clone() }),
        ];
        Self { launchers: launchers.into_iter().map(|l| (l.name(), l)).collect(), pipeline_cwd }
    }

    pub fn names(&self) -> Vec<&'static str> {
        self.launchers.keys().copied().collect()
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn WorkflowLauncher>> {
        self.launchers.get(name).cloned()
    }

    /// The working directory `results-pipeline` runs in; its `output/` is scanned for new files.
    pub fn pipeline_cwd(&self) -> &Path {
        &self.pipeline_cwd
    }
}
