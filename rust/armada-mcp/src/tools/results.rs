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
use std::time::SystemTime;

use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::CallToolResult;
use rmcp::{tool, tool_router};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::paths::confine;
use crate::server::{reply, ArmadaServer, ToolError};
use crate::tools::sweep::{run_to_completion, tail};

const OUTPUT_TAIL_LINES: usize = 40;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ChartFormat {
    Svg,
    Png,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResultsPipelineArgs {
    /// The pipeline's --experiment family, such as zerocopy, collectives or exp_e_scaling.
    pub experiment: String,
    /// Directory under the results root holding the run CSVs.
    pub local_dir: PathBuf,
    pub chart_format: ChartFormat,
}

fn snapshot(dirs: &[PathBuf]) -> BTreeMap<PathBuf, SystemTime> {
    let mut out = BTreeMap::new();
    for dir in dirs {
        walk(dir, &mut out);
    }
    out
}

fn walk(dir: &Path, out: &mut BTreeMap<PathBuf, SystemTime>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_dir() {
            walk(&entry.path(), out);
        } else if let Ok(modified) = meta.modified() {
            out.insert(entry.path(), modified);
        }
    }
}

impl ArmadaServer {
    async fn results_pipeline_impl(&self, args: ResultsPipelineArgs) -> Result<Value, ToolError> {
        let local = confine(&self.cfg.results_root, &args.local_dir)?;
        if !local.is_dir() {
            return Err(ToolError::Invalid(format!("local_dir {} is not a directory", local.display())));
        }
        let launcher = self
            .workflows
            .get("results-pipeline")
            .ok_or_else(|| ToolError::Invalid("results-pipeline is not registered".into()))?;
        let spec = launcher.build_args(&json!({
            "experiment": args.experiment,
            "local_dir": local,
            "chart_format": args.chart_format,
        }))?;
        let dirs = vec![local.clone(), self.workflows.pipeline_cwd().join("output")];
        let before = snapshot(&dirs);
        let (code, text) = run_to_completion(&spec, None).await?;
        if code != Some(0) {
            return Err(ToolError::Invalid(format!(
                "results pipeline exited with {code:?}:\n{}",
                tail(&text, OUTPUT_TAIL_LINES)
            )));
        }
        let changed: Vec<PathBuf> = snapshot(&dirs)
            .into_iter()
            .filter(|(path, modified)| before.get(path) != Some(modified))
            .map(|(path, _)| path)
            .collect();
        let with_ext = |exts: &[&str]| -> Vec<&PathBuf> {
            changed
                .iter()
                .filter(|p| p.extension().and_then(|e| e.to_str()).is_some_and(|e| exts.contains(&e)))
                .collect()
        };
        self.resources.register_tree(&local);
        Ok(json!({
            "charts": with_ext(&["png", "svg"]),
            "csvs": with_ext(&["csv"]),
            "exit_code": code,
            "output_tail": tail(&text, OUTPUT_TAIL_LINES),
        }))
    }
}

#[tool_router(router = results_router, vis = "pub(crate)")]
impl ArmadaServer {
    #[tool(
        description = "Run the results pipeline (python -m results.pipeline) on a directory under the results root \
                       and return the chart and CSV paths it created or changed."
    )]
    async fn results_pipeline(&self, Parameters(args): Parameters<ResultsPipelineArgs>) -> CallToolResult {
        reply(self.results_pipeline_impl(args).await)
    }
}
