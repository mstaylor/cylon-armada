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
use std::sync::{Arc, Mutex};

use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::model::{
    CallToolResult, ContentBlock, Implementation, ListResourcesResult, PaginatedRequestParams,
    ReadResourceRequestParams, ReadResourceResponse, ServerCapabilities, ServerConfig as McpServerInfo,
};
use rmcp::service::RequestContext;
use rmcp::{tool_handler, ErrorData as McpError, RoleServer, ServerHandler};
use serde::Serialize;

use crate::config::ServerConfig;
use crate::launch::rank::{LocalRankLauncher, RankLauncher};
use crate::launch::workflow::{Scripts, WorkflowRegistry};
use crate::paths::PathError;
use crate::plans::PlanStore;
use crate::resources::ResourceIndex;
use crate::store::ContextStore;
use crate::tools::sweep::SweepRuns;

/// Every tool failure. Tools return it as an `isError` result carrying its text.
#[derive(Debug, thiserror::Error)]
pub enum ToolError {
    #[error("{0}")]
    Invalid(String),
    #[error("no context table named {0:?}; create it with context_create or context_load")]
    UnknownTable(String),
    #[error("context table {0:?} already exists")]
    TableExists(String),
    #[error("embedding dimension mismatch for table {table:?}: expected {expected}, received {received}")]
    Dimension { table: String, expected: usize, received: usize },
    #[error(transparent)]
    Path(#[from] PathError),
    #[error("{0}")]
    Dag(String),
    #[error("context table {table:?}: {reason}")]
    Store { table: String, reason: String },
    #[error("{0}")]
    Io(String),
    /// A JSON report of the world sizes that ran and the one that failed.
    #[error("{0}")]
    RunFailed(String),
}

pub type Tables = Arc<Mutex<BTreeMap<String, Box<dyn ContextStore>>>>;

/// The MCP server. Each tool module adds its router in `with_parts`.
#[derive(Clone)]
pub struct ArmadaServer {
    pub(crate) cfg: Arc<ServerConfig>,
    pub(crate) tables: Tables,
    pub(crate) launcher: Arc<dyn RankLauncher>,
    pub(crate) resources: Arc<ResourceIndex>,
    pub(crate) workflows: WorkflowRegistry,
    pub(crate) plans: Arc<PlanStore>,
    pub(crate) sweeps: SweepRuns,
    tool_router: ToolRouter<Self>,
}

impl ArmadaServer {
    pub fn new(cfg: ServerConfig) -> Self {
        let workflows = WorkflowRegistry::new(&cfg, Scripts::standard(&cfg.repo_root));
        Self::with_workflows(cfg, workflows)
    }

    pub fn with_workflows(cfg: ServerConfig, workflows: WorkflowRegistry) -> Self {
        let launcher = Arc::new(LocalRankLauncher { rank_bin: cfg.rank_bin.clone() });
        Self::with_parts(cfg, launcher, workflows)
    }

    pub fn with_parts(cfg: ServerConfig, launcher: Arc<dyn RankLauncher>, workflows: WorkflowRegistry) -> Self {
        Self {
            cfg: Arc::new(cfg),
            tables: Arc::new(Mutex::new(BTreeMap::new())),
            launcher,
            resources: Arc::new(ResourceIndex::default()),
            workflows,
            plans: Arc::new(PlanStore::default()),
            sweeps: Arc::new(Mutex::new(Default::default())),
            tool_router: Self::dag_router()
                + Self::context_router()
                + Self::collective_router()
                + Self::sweep_router()
                + Self::results_router(),
        }
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for ArmadaServer {
    fn get_info(&self) -> McpServerInfo {
        McpServerInfo::new(ServerCapabilities::builder().enable_tools().enable_resources().build())
            .with_server_info(Implementation::new(env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION")))
            .with_instructions(
                "Cylon-armada tools: compile_dag checks Arrow schema edges of a workflow DAG; \
                 context_* tools manage named in-memory ContextTables, saved under the results root; \
                 run_collective runs a collective locally and lists every file it writes as a resource; \
                 plan_sweep validates and dry-runs a sweep, and run_sweep runs it only with confirm true.",
            )
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, McpError> {
        Ok(ListResourcesResult::with_all_items(self.resources.list()))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        self.resources.read(&request.uri, &self.cfg.results_root).map(Into::into)
    }
}

/// Turn a tool outcome into an MCP result: JSON text on success, the error text with `isError` otherwise.
pub fn reply<T: Serialize>(outcome: Result<T, ToolError>) -> CallToolResult {
    match outcome.and_then(|v| serde_json::to_string(&v).map_err(|e| ToolError::Io(e.to_string()))) {
        Ok(text) => CallToolResult::success(vec![ContentBlock::text(text)]),
        Err(e) => CallToolResult::error(vec![ContentBlock::text(e.to_string())]),
    }
}
