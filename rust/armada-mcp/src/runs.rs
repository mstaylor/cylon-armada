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

use std::path::Path;

use crate::server::ToolError;

/// `%Y%m%dT%H%M%SZ-<8 lowercase hex>`, unique per call.
pub fn new_run_id() -> String {
    let suffix = uuid::Uuid::new_v4().simple().to_string();
    format!("{}-{}", chrono::Utc::now().format("%Y%m%dT%H%M%SZ"), &suffix[..8])
}

/// Experiment names become directory names, so only `^[a-z0-9_]{1,32}$` is accepted.
pub fn validate_experiment(name: &str) -> Result<(), ToolError> {
    let ok = (1..=32).contains(&name.len())
        && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
    if ok {
        Ok(())
    } else {
        Err(ToolError::Invalid(format!(
            "experiment {name:?} must be 1 to 32 characters of lowercase letters, digits and underscores"
        )))
    }
}

/// Every sweep includes 1 and 2; `max` bounds local runs.
pub fn validate_world_sizes(sizes: &[u32], max: Option<u32>) -> Result<(), ToolError> {
    if !sizes.contains(&1) || !sizes.contains(&2) {
        return Err(ToolError::Invalid(format!(
            "world_sizes must include 1 (no-distribution baseline) and 2 (smallest distributed case); got {sizes:?}"
        )));
    }
    for (i, n) in sizes.iter().enumerate() {
        if *n == 0 {
            return Err(ToolError::Invalid(format!("world size 0 is not a world size; got {sizes:?}")));
        }
        if sizes[..i].contains(n) {
            return Err(ToolError::Invalid(format!("world size {n} appears twice in {sizes:?}")));
        }
        if let Some(max) = max.filter(|max| n > max) {
            return Err(ToolError::Invalid(format!(
                "world size {n} exceeds ARMADA_MAX_LOCAL_WORLD_SIZE={max} for local runs"
            )));
        }
    }
    Ok(())
}

/// One communicator per world size, so Redis rank assignment cannot collide across sizes or runs.
pub fn comm_name(experiment: &str, run_id: &str, world_size: u32) -> String {
    format!("armada-{experiment}-{run_id}-w{world_size}")
}

pub async fn git_head(dir: &Path) -> Result<String, String> {
    let out = tokio::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(dir)
        .output()
        .await
        .map_err(|e| format!("cannot run git in {}: {e}", dir.display()))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        Err(format!("git rev-parse HEAD in {}: {}", dir.display(), String::from_utf8_lossy(&out.stderr).trim()))
    }
}
