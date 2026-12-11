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

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::CallToolResult;
use rmcp::{tool, tool_router};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::launch::workflow::CommandSpec;
use crate::runs::new_run_id;
use crate::server::{reply, ArmadaServer, ToolError};

const DRY_RUN_TAIL_LINES: usize = 50;
const STATUS_TAIL_LINES: usize = 40;

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum DriverArg {
    LocalRunner,
    CloudSweep,
    RivannaExpb,
}

impl DriverArg {
    fn name(self) -> &'static str {
        match self {
            DriverArg::LocalRunner => "local-runner",
            DriverArg::CloudSweep => "cloud-sweep",
            DriverArg::RivannaExpb => "rivanna-expb",
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlanSweepArgs {
    pub driver: DriverArg,
    /// Driver arguments, including experiment. Every argument the driver would otherwise default is required.
    pub args: Map<String, Value>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunSweepArgs {
    pub plan_id: String,
    /// Must be true; the planned command runs exactly as shown by plan_sweep.
    pub confirm: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SweepStatusArgs {
    pub run_id: String,
}

/// A detached sweep process; `exit` is None while it runs.
#[derive(Clone)]
pub struct SweepRun {
    pub log: PathBuf,
    pub exit: Arc<Mutex<Option<Option<i32>>>>,
}

pub type SweepRuns = Arc<Mutex<HashMap<String, SweepRun>>>;

pub(crate) fn tail(text: &str, lines: usize) -> String {
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

pub(crate) fn argv(spec: &CommandSpec) -> String {
    std::iter::once(spec.program.to_string_lossy().to_string()).chain(spec.args.iter().cloned()).collect::<Vec<_>>().join(" ")
}

/// Run to completion, capturing stdout then stderr; killed if the `(limit, config key)` timeout passes.
pub(crate) async fn run_to_completion(
    spec: &CommandSpec,
    timeout: Option<(Duration, &'static str)>,
) -> Result<(Option<i32>, String), ToolError> {
    check_cwd(spec)?;
    let child = tokio::process::Command::new(&spec.program)
        .args(&spec.args)
        .envs(&spec.env)
        .current_dir(&spec.cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| ToolError::Io(format!("cannot start {}: {e}", argv(spec))))?;
    let output = match timeout {
        Some((limit, key)) => tokio::time::timeout(limit, child.wait_with_output()).await.map_err(|_| {
            ToolError::Io(format!("{} did not finish within {key}={}s and was killed", argv(spec), limit.as_secs()))
        })?,
        None => child.wait_with_output().await,
    }
    .map_err(|e| ToolError::Io(format!("{}: {e}", argv(spec))))?;
    let mut text = String::from_utf8_lossy(&output.stdout).to_string();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    Ok((output.status.code(), text))
}

fn check_cwd(spec: &CommandSpec) -> Result<(), ToolError> {
    if spec.cwd.is_dir() {
        Ok(())
    } else {
        Err(ToolError::Invalid(format!(
            "working directory {} does not exist; check ARMADA_REPO_ROOT",
            spec.cwd.display()
        )))
    }
}

fn on_path(program: &str) -> bool {
    std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).any(|d| d.join(program).is_file()))
        .unwrap_or(false)
}

fn io(path: &Path, e: impl std::fmt::Display) -> ToolError {
    ToolError::Io(format!("{}: {e}", path.display()))
}

impl ArmadaServer {
    async fn plan_sweep_impl(&self, args: PlanSweepArgs) -> Result<Value, ToolError> {
        let launcher = self
            .workflows
            .get(args.driver.name())
            .ok_or_else(|| ToolError::Invalid(format!("driver {} is not registered", args.driver.name())))?;
        let value = Value::Object(args.args);
        let command = launcher.build_args(&value)?;
        let experiment = value["experiment"].as_str().unwrap_or_default().to_string();
        let mut warnings = Vec::new();
        let dry_run = match launcher.dry_run_args(&value)? {
            Some(spec) => {
                let (code, text) = run_to_completion(&spec, Some((self.cfg.dry_run_timeout, "ARMADA_DRY_RUN_TIMEOUT_S"))).await?;
                if code != Some(0) {
                    return Err(ToolError::Invalid(format!(
                        "dry run exited with {code:?}; no plan was stored:\n{}",
                        tail(&text, DRY_RUN_TAIL_LINES)
                    )));
                }
                json!({"command": argv(&spec), "exit_code": code, "output_tail": tail(&text, DRY_RUN_TAIL_LINES)})
            }
            None => {
                warnings.push(format!("{} has no dry run; nothing was executed while planning", launcher.name()));
                Value::Null
            }
        };
        if launcher.touches_aws() {
            warnings.push("run_sweep with confirm true will run this command against AWS and spend money".into());
        }
        let plan_id = self.plans.insert(launcher.name(), launcher.platform(), experiment.clone(), command.clone());
        Ok(json!({
            "plan_id": plan_id,
            "driver": launcher.name(),
            "experiment": experiment,
            "command": command,
            "argv": argv(&command),
            "dry_run": dry_run,
            "estimate": launcher.estimate(&value),
            "touches_aws": launcher.touches_aws(),
            "expires_in_s": self.cfg.plan_ttl.as_secs(),
            "warnings": warnings,
        }))
    }

    async fn run_sweep_impl(&self, args: RunSweepArgs) -> Result<Value, ToolError> {
        if !args.confirm {
            return Err(ToolError::Invalid(
                "run_sweep needs confirm: true after the person has reviewed the plan; the plan is still usable".into(),
            ));
        }
        let plan = self.plans.peek(&args.plan_id, Instant::now(), self.cfg.plan_ttl)?;
        if plan.driver == "rivanna-expb" && !on_path("sbatch") {
            return Err(ToolError::Invalid(format!(
                "sbatch not found; run the planned command on Rivanna: {}",
                argv(&plan.command)
            )));
        }
        check_cwd(&plan.command)?;
        let plan = self.plans.take(&args.plan_id, Instant::now(), self.cfg.plan_ttl)?;
        let run_id = new_run_id();
        let results_dir = self.cfg.results_root.join(plan.platform).join(&plan.experiment);
        let sweeps = results_dir.join("sweeps");
        std::fs::create_dir_all(&sweeps).map_err(|e| io(&sweeps, e))?;
        let log = sweeps.join(format!("{run_id}.log"));
        let out = File::create(&log).map_err(|e| io(&log, e))?;
        let err = out.try_clone().map_err(|e| io(&log, e))?;
        let spec = &plan.command;
        let mut child = tokio::process::Command::new(&spec.program)
            .args(&spec.args)
            .envs(&spec.env)
            .current_dir(&spec.cwd)
            .stdin(Stdio::null())
            .stdout(out)
            .stderr(err)
            .process_group(0)
            .spawn()
            .map_err(|e| ToolError::Io(format!("cannot start {}: {e}", argv(spec))))?;
        let run = SweepRun { log: log.clone(), exit: Arc::new(Mutex::new(None)) };
        let exit = run.exit.clone();
        tokio::spawn(async move {
            let code = child.wait().await.ok().and_then(|s| s.code());
            *exit.lock().unwrap_or_else(|e| e.into_inner()) = Some(code);
        });
        self.sweeps.lock().unwrap_or_else(|e| e.into_inner()).insert(run_id.clone(), run);
        Ok(json!({
            "run_id": run_id,
            "plan_id": plan.plan_id,
            "driver": plan.driver,
            "log_path": log,
            "results_dir": results_dir,
            "argv": argv(spec),
        }))
    }

    fn sweep_status_impl(&self, args: SweepStatusArgs) -> Result<Value, ToolError> {
        let run = self
            .sweeps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&args.run_id)
            .cloned()
            .ok_or_else(|| ToolError::Invalid(format!("no sweep {:?} was started by this server session", args.run_id)))?;
        let exit = *run.exit.lock().unwrap_or_else(|e| e.into_inner());
        let text = std::fs::read_to_string(&run.log).map_err(|e| io(&run.log, e))?;
        Ok(json!({
            "run_id": args.run_id,
            "state": if exit.is_some() { "exited" } else { "running" },
            "exit_code": exit.flatten(),
            "log_path": run.log,
            "log_tail": tail(&text, STATUS_TAIL_LINES),
        }))
    }
}

#[tool_router(router = sweep_router, vis = "pub(crate)")]
impl ArmadaServer {
    #[tool(
        description = "Plan a sweep with local-runner, cloud-sweep or rivanna-expb. Validates every argument \
                       (world_sizes must include 1 and 2), runs only the driver's dry run, and returns a plan id, \
                       the exact command, the dry-run output and an estimate of executions and worker invocations. \
                       Nothing is submitted; run_sweep with confirm true does that."
    )]
    async fn plan_sweep(&self, Parameters(args): Parameters<PlanSweepArgs>) -> CallToolResult {
        reply(self.plan_sweep_impl(args).await)
    }

    #[tool(
        description = "Run a plan from plan_sweep in this session, before it expires, exactly once. \
                       Requires confirm true, given only after the person approved the plan; cloud-sweep spends AWS money. \
                       Returns a run id and log path; poll sweep_status."
    )]
    async fn run_sweep(&self, Parameters(args): Parameters<RunSweepArgs>) -> CallToolResult {
        reply(self.run_sweep_impl(args).await)
    }

    #[tool(description = "State (running or exited), exit code and the last 40 log lines of a sweep started by run_sweep.")]
    fn sweep_status(&self, Parameters(args): Parameters<SweepStatusArgs>) -> CallToolResult {
        reply(self.sweep_status_impl(args))
    }
}
