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

use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Timing<'a> {
    pub rank: u32,
    pub world_size: u32,
    pub comm_name: &'a str,
    pub op: &'a str,
    pub channel: &'a str,
    pub distributed: bool,
    pub wall_ms: f64,
    pub setup_ms: f64,
    pub bytes_in: u64,
    pub bytes_out: u64,
}

/// The one-line JSON error a failed rank prints on stderr.
#[derive(Debug, Default, Serialize)]
pub struct RankError {
    pub rank: Option<u32>,
    pub world_size: Option<u32>,
    pub comm_name: Option<String>,
    pub op: Option<String>,
    pub error: String,
}

pub fn write_timing(path: &Path, timing: &Timing) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let mut line = serde_json::to_string(timing).map_err(|e| e.to_string())?;
    line.push('\n');
    std::fs::write(path, line).map_err(|e| format!("cannot write timing {}: {e}", path.display()))
}