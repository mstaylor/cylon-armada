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

use std::path::PathBuf;
use std::time::Duration;

use armada_mcp::config::ServerConfig;
use tempfile::TempDir;

#[test]
fn missing_results_root_names_the_variable() {
    let dir = TempDir::new().unwrap();
    let mut vars = support::vars(dir.path());
    vars.remove("ARMADA_RESULTS_ROOT");
    let err = ServerConfig::resolve(&vars, None).unwrap_err().to_string();
    assert!(err.contains("ARMADA_RESULTS_ROOT"), "{err}");
}

#[test]
fn env_beats_config_file() {
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("armada.toml");
    std::fs::write(
        &file,
        format!(
            "results_root = {:?}\nconda_env = \"from_file\"\nrank_timeout_s = 99\n",
            dir.path().join("from_file").to_string_lossy()
        ),
    )
    .unwrap();
    let mut vars = support::vars(dir.path());
    vars.remove("ARMADA_RESULTS_ROOT");
    vars.remove("ARMADA_RANK_TIMEOUT_S");
    vars.insert("ARMADA_CONDA_ENV".into(), "from_env".into());
    let cfg = ServerConfig::resolve(&vars, Some(&file)).unwrap();
    assert_eq!(cfg.conda_env, "from_env");
    assert_eq!(cfg.results_root, dir.path().join("from_file"));
    assert_eq!(cfg.rank_timeout, Duration::from_secs(99));
}

#[test]
fn tilde_path_is_rejected_with_expand_hint() {
    let dir = TempDir::new().unwrap();
    let mut vars = support::vars(dir.path());
    vars.insert("ARMADA_RESULTS_ROOT".into(), "~/cylon_experiments".into());
    let err = ServerConfig::resolve(&vars, None).unwrap_err().to_string();
    assert!(err.contains("ARMADA_RESULTS_ROOT"), "{err}");
    assert!(err.contains("expand"), "{err}");
}

#[test]
fn relative_path_is_rejected() {
    let dir = TempDir::new().unwrap();
    let mut vars = support::vars(dir.path());
    vars.insert("ARMADA_RANK_BIN".into(), "target/debug/armada-rank".into());
    let err = ServerConfig::resolve(&vars, None).unwrap_err().to_string();
    assert!(err.contains("ARMADA_RANK_BIN") && err.contains("absolute"), "{err}");
}

#[test]
fn passthrough_collects_redis_and_fmi_vars() {
    let dir = TempDir::new().unwrap();
    let mut vars = support::vars(dir.path());
    for (k, v) in [
        ("REDIS_HOST", "10.0.0.1"),
        ("REDIS_PORT", "6379"),
        ("CYLON_REDIS_NAMESPACE", "ns"),
        ("TCPUNCH_HOST", "rdv"),
        ("TCPUNCH_PORT", "10000"),
        ("FMI_MAX_TIMEOUT", "20000"),
        ("FMI_NONBLOCKING", "true"),
        ("HOME", "/home/someone"),
        ("PATH", "/usr/bin"),
    ] {
        vars.insert(k.into(), v.into());
    }
    let cfg = ServerConfig::resolve(&vars, None).unwrap();
    let keys: Vec<&str> = cfg.passthrough_env.keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        vec![
            "CYLON_REDIS_NAMESPACE",
            "FMI_MAX_TIMEOUT",
            "FMI_NONBLOCKING",
            "REDIS_HOST",
            "REDIS_PORT",
            "TCPUNCH_HOST",
            "TCPUNCH_PORT"
        ]
    );
    assert_eq!(cfg.rank_bin, PathBuf::from("/usr/bin/true"));
}

#[test]
fn missing_conda_prefix_names_the_variable() {
    let dir = TempDir::new().unwrap();
    let mut vars = support::vars(dir.path());
    vars.remove("ARMADA_CONDA_PREFIX");
    let err = ServerConfig::resolve(&vars, None).unwrap_err().to_string();
    assert!(err.contains("ARMADA_CONDA_PREFIX"), "{err}");
}

#[test]
fn missing_dry_run_timeout_names_the_variable() {
    let dir = TempDir::new().unwrap();
    let mut vars = support::vars(dir.path());
    vars.remove("ARMADA_DRY_RUN_TIMEOUT_S");
    let err = ServerConfig::resolve(&vars, None).unwrap_err().to_string();
    assert!(err.contains("ARMADA_DRY_RUN_TIMEOUT_S"), "{err}");
}
