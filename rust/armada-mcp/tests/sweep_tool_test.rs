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

use std::path::{Path, PathBuf};
use std::time::Duration;

use armada_mcp::config::ServerConfig;
use armada_mcp::launch::workflow::{PythonEntry, Scripts, WorkflowRegistry};
use armada_mcp::server::ArmadaServer;
use rmcp::service::RunningService;
use rmcp::RoleClient;
use serde_json::{json, Value};
use support::{call, client_for, try_call};
use tempfile::TempDir;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

struct Env {
    dir: TempDir,
    cfg: ServerConfig,
}

impl Env {
    fn new(ttl_s: u64) -> Self {
        let dir = TempDir::new().unwrap();
        let results = dir.path().join("results");
        std::fs::create_dir_all(&results).unwrap();
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(repo.join("target/shared/scripts")).unwrap();
        let mut vars = support::vars(&results);
        vars.insert("ARMADA_REPO_ROOT".into(), repo.to_string_lossy().into());
        vars.insert("ARMADA_PLAN_TTL_S".into(), ttl_s.to_string());
        vars.insert("CONDA_EXE".into(), std::env::var("CONDA_EXE").expect("CONDA_EXE must be set for sweep tests"));
        let mut cfg = ServerConfig::resolve(&vars, None).unwrap();
        cfg.passthrough_env.insert("FAKE_DRIVER_LOG".into(), dir.path().join("driver.log").to_string_lossy().into());
        cfg.passthrough_env.insert("FAKE_DRIVER_ENV_LOG".into(), dir.path().join("driver_env.log").to_string_lossy().into());
        Self { dir, cfg }
    }

    fn fake_py() -> PathBuf {
        Path::new(FIXTURES).join("fake_driver.py")
    }

    fn registry(&self) -> WorkflowRegistry {
        let scripts = Scripts {
            cloud_sweep: Self::fake_py(),
            local_runner: Self::fake_py(),
            rivanna_expb: Path::new(FIXTURES).join("fake_driver.sh"),
            results_pipeline: PythonEntry::Script(Self::fake_py()),
        };
        WorkflowRegistry::new(&self.cfg, scripts)
    }

    async fn client(&self) -> RunningService<RoleClient, ()> {
        client_for(ArmadaServer::with_workflows(self.cfg.clone(), self.registry())).await
    }

    fn log_lines(&self) -> Vec<Value> {
        std::fs::read_to_string(self.dir.path().join("driver.log"))
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap_or_else(|_| json!(l)))
            .collect()
    }

    fn env_lines(&self) -> Vec<Value> {
        std::fs::read_to_string(self.dir.path().join("driver_env.log"))
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    fn results(&self) -> PathBuf {
        self.dir.path().join("results")
    }
}

fn cloud_args() -> Value {
    json!({
        "experiment": "expe_smoke",
        "account_id": "000000000000",
        "region": "us-east-1",
        "results_bucket": "example-bucket",
        "arch": "lambda-python",
        "scenario": "hydrology",
        "world_sizes": [1, 2, 4],
        "scaling": ["weak"],
        "task_count": 1,
        "runs": 4,
        "max_parallel": 10,
        "context_backend": "redis",
        "fmi_channel": "direct-redis",
        "poll_interval": 20,
        "timeout": 600,
    })
}

fn local_args() -> Value {
    json!({"experiment": "local_smoke", "tasks": [4], "thresholds": [0.8], "dimensions": [256], "runs": 4,
           "backends": ["NUMPY"], "context_backend": "cylon", "sampling": "stratified", "seed": 0})
}

fn rivanna_args() -> Value {
    json!({"experiment": "expb", "world_sizes": [1, 2], "sif_image": "/scratch/x.sif",
           "redis_host": "redis.example", "redis_port": 6379, "results_dir_host": "/scratch/expb",
           "channel": "ucc", "collectives": ["allgather", "broadcast"], "msg_sizes": [8, 64],
           "warmup": 3, "reps": 20, "runs": 4})
}

fn plan(driver: &str, args: Value) -> Value {
    json!({"driver": driver, "args": args})
}

fn planned_argv(plan: &Value) -> Vec<String> {
    let args: Vec<String> = serde_json::from_value(plan["command"]["args"].clone()).unwrap();
    let script = Env::fake_py().to_string_lossy().to_string();
    let at = args.iter().position(|a| *a == script).expect("script path in argv");
    args[at + 1..].to_vec()
}

async fn wait_exited(c: &RunningService<RoleClient, ()>, run_id: &str) -> Value {
    for _ in 0..300 {
        let status = call(c, "sweep_status", json!({"run_id": run_id})).await.ok();
        if status["state"] == "exited" {
            return status;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("sweep {run_id} did not exit");
}

#[tokio::test]
async fn plan_sweep_rejects_world_sizes_missing_one_or_two() {
    let env = Env::new(600);
    let c = env.client().await;
    let mut args = cloud_args();
    args["world_sizes"] = json!([2, 4]);
    let text = call(&c, "plan_sweep", plan("cloud-sweep", args)).await.err();
    assert!(text.contains("must include 1 (no-distribution baseline) and 2"), "{text}");
    assert!(env.log_lines().is_empty());
}

#[tokio::test]
async fn plan_sweep_rejects_scenario_all() {
    let env = Env::new(600);
    let c = env.client().await;
    let mut args = cloud_args();
    args["scenario"] = json!("all");
    let text = call(&c, "plan_sweep", plan("cloud-sweep", args)).await.err();
    assert!(text.contains("scenario") && text.contains("all"), "{text}");
}

#[tokio::test]
async fn plan_sweep_requires_every_driver_argument() {
    let env = Env::new(600);
    let c = env.client().await;
    let full = cloud_args();
    for key in full.as_object().unwrap().keys() {
        let mut args = full.clone();
        args.as_object_mut().unwrap().remove(key);
        let text = call(&c, "plan_sweep", plan("cloud-sweep", args)).await.err();
        assert!(text.contains(key.as_str()), "missing {key}: {text}");
    }
    let mut collectives = full.clone();
    collectives["arch"] = json!("collectives");
    for key in ["scenario", "scaling", "task_count", "context_backend", "fmi_channel"] {
        collectives.as_object_mut().unwrap().remove(key);
    }
    let text = call(&c, "plan_sweep", plan("cloud-sweep", collectives)).await.err();
    for key in ["collectives", "msg_sizes", "channel"] {
        assert!(text.contains(key), "{key}: {text}");
    }
    let text = call(&c, "plan_sweep", plan("local-runner", json!({"experiment": "local_smoke"}))).await.err();
    for key in ["tasks", "thresholds", "dimensions", "runs", "backends", "context_backend", "sampling", "seed"] {
        assert!(text.contains(key), "{key}: {text}");
    }
    let text = call(&c, "plan_sweep", plan("rivanna-expb", json!({"experiment": "expb"}))).await.err();
    for key in ["world_sizes", "sif_image", "redis_host", "results_dir_host", "redis_port", "channel", "collectives", "msg_sizes", "warmup", "reps", "runs"] {
        assert!(text.contains(key), "{key}: {text}");
    }
    let mut typo = full.clone();
    typo["max_paralel"] = json!(5);
    let text = call(&c, "plan_sweep", plan("cloud-sweep", typo)).await.err();
    assert!(text.contains("max_paralel"), "{text}");
    assert!(env.log_lines().is_empty());
}

#[tokio::test]
async fn plan_sweep_runs_only_the_dry_run() {
    let env = Env::new(600);
    let c = env.client().await;
    let out = call(&c, "plan_sweep", plan("cloud-sweep", cloud_args())).await.ok();
    let lines = env.log_lines();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].as_array().unwrap().contains(&json!("--dry-run")));
    assert!(out["dry_run"]["output_tail"].as_str().unwrap().contains("DRY RUN"));
    assert_eq!(out["touches_aws"], true);
    assert!(!planned_argv(&out).contains(&"--dry-run".to_string()));
}

#[tokio::test]
async fn plan_estimate_counts_executions_and_invocations() {
    let env = Env::new(600);
    let c = env.client().await;
    let out = call(&c, "plan_sweep", plan("cloud-sweep", cloud_args())).await.ok();
    assert_eq!(out["estimate"]["executions"], 12);
    assert_eq!(out["estimate"]["worker_invocations"], 28);
}

#[tokio::test]
async fn fargate_with_ucc_is_rejected() {
    let env = Env::new(600);
    let c = env.client().await;
    for (key, value) in [("fmi_channel", "ucc"), ("channel", "ucx")] {
        let mut args = cloud_args();
        args["arch"] = json!("ecs-fargate");
        args[key] = json!(value);
        let text = call(&c, "plan_sweep", plan("cloud-sweep", args)).await.err();
        assert_eq!(
            text,
            "UCX and UCC cannot run on Fargate; use the direct Redis communicator or run the UCX comparison on Rivanna or EC2"
        );
    }
    assert!(env.log_lines().is_empty());
}

#[tokio::test]
async fn run_sweep_without_plan_is_rejected() {
    let env = Env::new(600);
    let c = env.client().await;
    let text = call(&c, "run_sweep", json!({"plan_id": "nope", "confirm": true})).await.err();
    assert!(text.contains("nope"), "{text}");
    assert!(env.log_lines().is_empty());
}

#[tokio::test]
async fn run_sweep_with_confirm_false_is_rejected_and_plan_stays_usable() {
    let env = Env::new(600);
    let c = env.client().await;
    let out = call(&c, "plan_sweep", plan("cloud-sweep", cloud_args())).await.ok();
    let id = out["plan_id"].as_str().unwrap();
    let text = call(&c, "run_sweep", json!({"plan_id": id, "confirm": false})).await.err();
    assert!(text.contains("confirm"), "{text}");
    assert_eq!(env.log_lines().len(), 1);
    let run = call(&c, "run_sweep", json!({"plan_id": id, "confirm": true})).await.ok();
    wait_exited(&c, run["run_id"].as_str().unwrap()).await;
    assert_eq!(env.log_lines().len(), 2);
}

#[tokio::test]
async fn expired_plan_is_rejected() {
    let env = Env::new(1);
    let c = env.client().await;
    let out = call(&c, "plan_sweep", plan("cloud-sweep", cloud_args())).await.ok();
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let text = call(&c, "run_sweep", json!({"plan_id": out["plan_id"], "confirm": true})).await.err();
    assert!(text.contains("expired"), "{text}");
    assert_eq!(env.log_lines().len(), 1);
}

#[tokio::test]
async fn plan_cannot_be_used_twice() {
    let env = Env::new(600);
    let c = env.client().await;
    let out = call(&c, "plan_sweep", plan("cloud-sweep", cloud_args())).await.ok();
    let args = json!({"plan_id": out["plan_id"], "confirm": true});
    let run = call(&c, "run_sweep", args.clone()).await.ok();
    wait_exited(&c, run["run_id"].as_str().unwrap()).await;
    let text = call(&c, "run_sweep", args).await.err();
    assert!(text.contains("already used"), "{text}");
    assert_eq!(env.log_lines().len(), 2);
}

#[tokio::test]
async fn run_sweep_executes_exactly_the_planned_argv() {
    let env = Env::new(600);
    let c = env.client().await;
    let out = call(&c, "plan_sweep", plan("cloud-sweep", cloud_args())).await.ok();
    let run = call(&c, "run_sweep", json!({"plan_id": out["plan_id"], "confirm": true})).await.ok();
    let log = run["log_path"].as_str().unwrap();
    assert!(log.starts_with(&env.results().join("aws/expe_smoke/sweeps").to_string_lossy().to_string()), "{log}");
    let status = wait_exited(&c, run["run_id"].as_str().unwrap()).await;
    assert_eq!(status["exit_code"], 0);
    assert!(status["log_tail"].as_str().unwrap().contains("RAN"));
    let lines = env.log_lines();
    assert_eq!(lines[1], json!(planned_argv(&out)));
    let mut dry = planned_argv(&out);
    dry.push("--dry-run".into());
    assert_eq!(lines[0], json!(dry));
}

#[tokio::test]
async fn rivanna_run_without_sbatch_is_refused_and_plan_stays_usable() {
    if which("sbatch") {
        return;
    }
    let env = Env::new(600);
    let c = env.client().await;
    let args = rivanna_args();
    let out = call(&c, "plan_sweep", plan("rivanna-expb", args)).await.ok();
    assert_eq!(out["command"]["env"]["SIF_IMAGE"], "/scratch/x.sif");
    let run = json!({"plan_id": out["plan_id"], "confirm": true});
    for _ in 0..2 {
        let text = call(&c, "run_sweep", run.clone()).await.err();
        assert!(text.starts_with("sbatch not found; run the planned command on Rivanna"), "{text}");
    }
    assert_eq!(env.log_lines().len(), 1);
}

fn which(program: &str) -> bool {
    std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).any(|d| d.join(program).is_file()))
        .unwrap_or(false)
}

#[tokio::test]
async fn no_tool_spawns_terraform_aws_or_docker() {
    let env = Env::new(600);
    let registry = WorkflowRegistry::new(&env.cfg, Scripts::standard(&env.cfg.repo_root));
    let samples = [
        ("cloud-sweep", cloud_args()),
        ("local-runner", local_args()),
        ("rivanna-expb", rivanna_args()),
        ("results-pipeline", json!({"experiment": "zerocopy", "local_dir": "/d", "chart_format": "png"})),
    ];
    assert_eq!(registry.names().len(), samples.len());
    for (name, args) in samples {
        let launcher = registry.get(name).unwrap();
        let mut specs = vec![launcher.build_args(&args).unwrap()];
        specs.extend(launcher.dry_run_args(&args).unwrap());
        for spec in specs {
            let program = spec.program.file_name().unwrap().to_string_lossy().to_string();
            assert!(program == "conda" || program == "bash", "{name}: {program}");
            for arg in &spec.args {
                for banned in ["terraform", "docker"] {
                    assert!(!arg.contains(banned), "{name}: {arg}");
                }
                assert_ne!(arg, "aws", "{name}");
            }
        }
    }
}

#[tokio::test]
async fn results_pipeline_returns_new_chart_and_csv_paths() {
    let env = Env::new(600);
    let c = env.client().await;
    let local = env.results().join("pipe");
    std::fs::create_dir_all(&local).unwrap();
    std::fs::write(local.join("old.csv"), "x\n").unwrap();
    let out = call(
        &c,
        "results_pipeline",
        json!({"experiment": "zerocopy", "local_dir": "pipe", "chart_format": "png"}),
    )
    .await
    .ok();
    assert_eq!(out["charts"], json!([local.join("charts/fake.png")]));
    assert_eq!(out["csvs"], json!([local.join("fake_summary.csv")]));
    let text = call(
        &c,
        "results_pipeline",
        json!({"experiment": "zerocopy", "local_dir": "../elsewhere", "chart_format": "png"}),
    )
    .await
    .err();
    assert!(text.contains("outside"), "{text}");
    let text = match try_call(&c, "results_pipeline", json!({"experiment": "zerocopy", "local_dir": "pipe"})).await {
        Ok(reply) => reply.err(),
        Err(protocol) => protocol,
    };
    assert!(text.contains("chart_format"), "{text}");
}

#[tokio::test]
async fn tool_descriptions_never_say_fmi() {
    let env = Env::new(600);
    let c = env.client().await;
    let tools = c.list_all_tools().await.unwrap();
    assert!(tools.iter().any(|t| t.name == "plan_sweep"));
    fn descriptions(v: &Value, out: &mut Vec<String>) {
        match v {
            Value::Object(map) => {
                for (k, v) in map {
                    if k == "description" {
                        if let Some(s) = v.as_str() {
                            out.push(s.to_string());
                        }
                    }
                    descriptions(v, out);
                }
            }
            Value::Array(items) => items.iter().for_each(|i| descriptions(i, out)),
            _ => {}
        }
    }
    for tool in tools {
        let mut texts = vec![tool.description.as_deref().unwrap_or_default().to_string()];
        descriptions(&serde_json::to_value(&*tool.input_schema).unwrap(), &mut texts);
        for text in texts {
            assert!(!text.to_lowercase().contains("fmi"), "{}: {text}", tool.name);
        }
    }
}

#[tokio::test]
async fn python_drivers_get_conda_lib_and_repo_python_paths() {
    let env = Env::new(600);
    let c = env.client().await;
    let out = call(&c, "plan_sweep", plan("cloud-sweep", cloud_args())).await.ok();
    let ld = out["command"]["env"]["LD_LIBRARY_PATH"].as_str().unwrap().to_string();
    let py = out["command"]["env"]["PYTHONPATH"].as_str().unwrap().to_string();
    assert!(ld.starts_with("/opt/conda/envs/cylon_dev/lib"), "{ld}");
    assert!(py.starts_with(&format!("{}/python", env.cfg.repo_root.display())), "{py}");
    let seen = env.env_lines();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0]["LD_LIBRARY_PATH"], json!(ld));
    assert_eq!(seen[0]["PYTHONPATH"], json!(py));
}

#[tokio::test]
async fn local_runner_plan_states_every_runner_setting() {
    let env = Env::new(600);
    let registry = env.registry();
    let spec = registry.get("local-runner").unwrap().build_args(&local_args()).unwrap();
    let argv = spec.args.join(" ");
    for part in ["--backends NUMPY", "--context-backend cylon", "--sampling stratified", "--seed 0", "--runs 4"] {
        assert!(argv.contains(part), "{part}: {argv}");
    }
    assert_eq!(spec.env.get("CONTEXT_BACKEND").map(String::as_str), Some("cylon"));
}

#[tokio::test]
async fn rivanna_plan_sets_every_script_variable() {
    let env = Env::new(600);
    let c = env.client().await;
    let out = call(&c, "plan_sweep", plan("rivanna-expb", rivanna_args())).await.ok();
    let e = &out["command"]["env"];
    assert_eq!(e["CHANNEL"], "ucc");
    assert_eq!(e["COLLECTIVES"], "allgather broadcast");
    assert_eq!(e["MSG_SIZES"], "8 64");
    assert_eq!(e["WARMUP"], "3");
    assert_eq!(e["REPS"], "20");
    assert_eq!(e["RUNS"], "4");
    assert_eq!(e["REDIS_PORT"], "6379");
    assert_eq!(e["REDIS_HOST"], "redis.example");
}

#[tokio::test]
async fn slow_dry_run_is_killed_at_the_dry_run_timeout_not_the_rank_timeout() {
    let mut env = Env::new(600);
    env.cfg.dry_run_timeout = Duration::from_secs(1);
    env.cfg.rank_timeout = Duration::from_secs(600);
    env.cfg.passthrough_env.insert("FAKE_DRIVER_DRY_RUN_SLEEP_S".into(), "30".into());
    let c = env.client().await;
    let started = std::time::Instant::now();
    let text = call(&c, "plan_sweep", plan("cloud-sweep", cloud_args())).await.err();
    assert!(started.elapsed() < Duration::from_secs(20), "{:?}", started.elapsed());
    assert!(text.contains("ARMADA_DRY_RUN_TIMEOUT_S"), "{text}");
    let text = call(&c, "run_sweep", json!({"plan_id": "plan-anything", "confirm": true})).await.err();
    assert!(text.contains("no plan"), "{text}");
}
