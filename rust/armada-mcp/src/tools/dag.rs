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

use cylon_armada::dag::{self, AgentOperator, CollectivePattern, WorkflowDag};
use cylon_armada::schema_json::schema_from_json;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::CallToolResult;
use rmcp::{tool, tool_router};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::server::{reply, ArmadaServer, ToolError};

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PatternArg {
    Scatter,
    ScatterGather,
    Reduce,
    PointToPoint,
    Broadcast,
    AllGather,
}

impl From<PatternArg> for CollectivePattern {
    fn from(p: PatternArg) -> Self {
        match p {
            PatternArg::Scatter => CollectivePattern::Scatter,
            PatternArg::ScatterGather => CollectivePattern::ScatterGather,
            PatternArg::Reduce => CollectivePattern::Reduce,
            PatternArg::PointToPoint => CollectivePattern::PointToPoint,
            PatternArg::Broadcast => CollectivePattern::Broadcast,
            PatternArg::AllGather => CollectivePattern::AllGather,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CompileMode {
    Check,
    Compile,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct OperatorArg {
    pub name: String,
    pub pattern: PatternArg,
    /// Array of Arrow fields: {"name", "nullable", "type"}.
    pub schema_in: Value,
    /// Array of Arrow fields: {"name", "nullable", "type"}.
    pub schema_out: Value,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct CompileDagArgs {
    pub operators: Vec<OperatorArg>,
    /// Data-flow edges as [producer, consumer] operator names.
    pub edges: Vec<(String, String)>,
    pub mode: CompileMode,
}

fn build_dag(args: &CompileDagArgs) -> Result<WorkflowDag, ToolError> {
    let operators = args
        .operators
        .iter()
        .map(|op| {
            let schema = |which: &str, v: &Value| {
                schema_from_json(v).map_err(|e| ToolError::Invalid(format!("operator {} {which}: {e}", op.name)))
            };
            Ok(AgentOperator {
                name: op.name.clone(),
                pattern: op.pattern.into(),
                schema_in: schema("schema_in", &op.schema_in)?,
                schema_out: schema("schema_out", &op.schema_out)?,
            })
        })
        .collect::<Result<Vec<_>, ToolError>>()?;
    Ok(WorkflowDag { operators, edges: args.edges.clone() })
}

fn compile_dag(args: &CompileDagArgs) -> Result<Value, ToolError> {
    let dag = build_dag(args)?;
    match args.mode {
        CompileMode::Check => Ok(json!({ "edges": dag::check_edges(&dag) })),
        CompileMode::Compile => dag::compile(&dag)
            .map(|plan| json!(plan))
            .map_err(|e| ToolError::Dag(e.to_string())),
    }
}

#[tool_router(router = dag_router, vis = "pub(crate)")]
impl ArmadaServer {
    #[tool(
        description = "Check or compile a workflow DAG. Each edge needs every consumer input field, \
                       matched by name, with an equal type and no nullable producer field feeding a \
                       non-nullable consumer field. mode=check reports every edge as zero_copy or convert; \
                       mode=compile returns the plan or fails on the first incompatible edge."
    )]
    fn compile_dag(&self, Parameters(args): Parameters<CompileDagArgs>) -> CallToolResult {
        reply(compile_dag(&args))
    }
}
