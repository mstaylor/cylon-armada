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
use std::time::Duration;

/// Server settings, resolved from env, then the TOML file, with no defaults.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub results_root: PathBuf,
    pub repo_root: PathBuf,
    pub conda_env: String,
    pub conda_exe: PathBuf,
    pub conda_prefix: PathBuf,
    pub rank_bin: PathBuf,
    pub max_local_world_size: u32,
    pub rank_timeout: Duration,
    pub dry_run_timeout: Duration,
    pub plan_ttl: Duration,
    pub passthrough_env: BTreeMap<String, String>,
    /// `LD_LIBRARY_PATH` and `PYTHONPATH` for Python drivers: the conda env's lib and the repo's python dir first.
    pub python_env: BTreeMap<String, String>,
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("{key} is not set in env or the config file, and has no default")]
    Missing { key: &'static str },
    #[error("{key}={value:?} starts with '~'; expand it to an absolute path")]
    Tilde { key: &'static str, value: String },
    #[error("{key}={value:?} must be an absolute path")]
    NotAbsolute { key: &'static str, value: String },
    #[error("{key}={value:?} is invalid; expected {expected}")]
    Invalid { key: &'static str, value: String, expected: &'static str },
    #[error("cannot read config file {path}: {reason}")]
    File { path: String, reason: String },
}

const PASSTHROUGH: &[&str] = &["REDIS_HOST", "REDIS_PORT", "CYLON_REDIS_NAMESPACE", "TCPUNCH_HOST", "TCPUNCH_PORT"];

struct Sources<'a> {
    vars: &'a BTreeMap<String, String>,
    file: toml::Table,
}

impl Sources<'_> {
    fn get(&self, key: &'static str) -> Result<String, ConfigError> {
        if let Some(v) = self.vars.get(key).filter(|v| !v.trim().is_empty()) {
            return Ok(v.clone());
        }
        let file_key = key.trim_start_matches("ARMADA_").to_ascii_lowercase();
        match self.file.get(&file_key) {
            Some(toml::Value::String(s)) if !s.trim().is_empty() => Ok(s.clone()),
            Some(toml::Value::Integer(i)) => Ok(i.to_string()),
            Some(other) => Err(ConfigError::Invalid {
                key,
                value: other.to_string(),
                expected: "a string or an integer",
            }),
            None => Err(ConfigError::Missing { key }),
        }
    }

    fn path(&self, key: &'static str) -> Result<PathBuf, ConfigError> {
        let value = self.get(key)?;
        if value.starts_with('~') {
            return Err(ConfigError::Tilde { key, value });
        }
        let path = PathBuf::from(&value);
        if !path.is_absolute() {
            return Err(ConfigError::NotAbsolute { key, value });
        }
        Ok(path)
    }

    fn positive(&self, key: &'static str) -> Result<u64, ConfigError> {
        let value = self.get(key)?;
        value
            .parse::<u64>()
            .ok()
            .filter(|v| *v > 0)
            .ok_or(ConfigError::Invalid { key, value, expected: "a positive integer" })
    }
}

impl ServerConfig {
    /// Resolve from process variables, then `file`, failing on the first missing key.
    pub fn resolve(vars: &BTreeMap<String, String>, file: Option<&Path>) -> Result<Self, ConfigError> {
        let file = match file {
            Some(path) => {
                let text = std::fs::read_to_string(path).map_err(|e| ConfigError::File {
                    path: path.display().to_string(),
                    reason: e.to_string(),
                })?;
                text.parse::<toml::Table>().map_err(|e| ConfigError::File {
                    path: path.display().to_string(),
                    reason: e.to_string(),
                })?
            }
            None => toml::Table::new(),
        };
        let src = Sources { vars, file };
        let max_local_world_size = src.positive("ARMADA_MAX_LOCAL_WORLD_SIZE")?;
        let repo_root = src.path("ARMADA_REPO_ROOT")?;
        let conda_prefix = src.path("ARMADA_CONDA_PREFIX")?;
        let prepend = |first: PathBuf, key: &str| match vars.get(key).filter(|v| !v.is_empty()) {
            Some(rest) => format!("{}:{rest}", first.display()),
            None => first.display().to_string(),
        };
        let python_env = BTreeMap::from([
            ("LD_LIBRARY_PATH".to_string(), prepend(conda_prefix.join("lib"), "LD_LIBRARY_PATH")),
            ("PYTHONPATH".to_string(), prepend(repo_root.join("python"), "PYTHONPATH")),
        ]);
        Ok(Self {
            results_root: src.path("ARMADA_RESULTS_ROOT")?,
            repo_root,
            conda_env: src.get("ARMADA_CONDA_ENV")?,
            conda_exe: src.path("CONDA_EXE")?,
            conda_prefix,
            python_env,
            rank_bin: src.path("ARMADA_RANK_BIN")?,
            max_local_world_size: u32::try_from(max_local_world_size).map_err(|_| ConfigError::Invalid {
                key: "ARMADA_MAX_LOCAL_WORLD_SIZE",
                value: max_local_world_size.to_string(),
                expected: "a positive 32-bit integer",
            })?,
            rank_timeout: Duration::from_secs(src.positive("ARMADA_RANK_TIMEOUT_S")?),
            dry_run_timeout: Duration::from_secs(src.positive("ARMADA_DRY_RUN_TIMEOUT_S")?),
            plan_ttl: Duration::from_secs(src.positive("ARMADA_PLAN_TTL_S")?),
            passthrough_env: vars
                .iter()
                .filter(|(k, _)| PASSTHROUGH.contains(&k.as_str()) || k.starts_with("FMI_"))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        })
    }
}
