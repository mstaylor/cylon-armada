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

use std::path::PathBuf;

use cylon_armada::context::{ContextMetadata, ContextTable};
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::CallToolResult;
use rmcp::{tool, tool_router};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::paths::confine;
use crate::server::{reply, ArmadaServer, ToolError};
use crate::store::{self, ContextStore};

#[derive(Debug, Deserialize, JsonSchema)]
pub struct CreateArgs {
    pub table: String,
    pub embedding_dim: usize,
    /// Maximum live entries before least-recently-used eviction; omit or 0 for unbounded.
    pub capacity: Option<usize>,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct MetadataArg {
    #[serde(default)]
    pub workflow_id: String,
    #[serde(default)]
    pub response: String,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub input_tokens: i64,
    #[serde(default)]
    pub output_tokens: i64,
    #[serde(default)]
    pub cost_usd: f64,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct PutArgs {
    pub table: String,
    pub context_id: String,
    pub embedding: Vec<f32>,
    #[serde(default)]
    pub metadata: MetadataArg,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct GetArgs {
    pub table: String,
    pub context_id: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchArgs {
    pub table: String,
    pub query: Vec<f32>,
    /// Minimum cosine similarity for a hit.
    pub threshold: f32,
    /// Maximum hits returned, highest similarity first.
    pub top_k: usize,
    pub workflow_id: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SaveArgs {
    pub table: String,
    /// Path under the results root.
    pub path: PathBuf,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct LoadArgs {
    /// Name for the loaded table; must not exist yet.
    pub table: String,
    /// Path under the results root.
    pub path: PathBuf,
    pub capacity: Option<usize>,
}

impl ArmadaServer {
    fn with_table<T>(
        &self,
        table: &str,
        f: impl FnOnce(&mut dyn ContextStore) -> Result<T, ToolError>,
    ) -> Result<T, ToolError> {
        let mut tables = self.tables.lock().map_err(|_| ToolError::Io("context tables lock poisoned".into()))?;
        let store = tables.get_mut(table).ok_or_else(|| ToolError::UnknownTable(table.to_string()))?;
        f(store.as_mut())
    }

    fn insert_table(&self, table: &str, store: Box<dyn ContextStore>) -> Result<(), ToolError> {
        let mut tables = self.tables.lock().map_err(|_| ToolError::Io("context tables lock poisoned".into()))?;
        if tables.contains_key(table) {
            return Err(ToolError::TableExists(table.to_string()));
        }
        tables.insert(table.to_string(), store);
        Ok(())
    }

    fn create(&self, args: CreateArgs) -> Result<Value, ToolError> {
        if args.embedding_dim == 0 {
            return Err(ToolError::Invalid("embedding_dim must be at least 1".into()));
        }
        let capacity = args.capacity.unwrap_or(0);
        let table = ContextTable::with_capacity(args.embedding_dim, capacity)
            .map_err(|e| store_error(&args.table, e))?;
        self.insert_table(&args.table, Box::new(table))?;
        Ok(json!({"table": args.table, "embedding_dim": args.embedding_dim, "capacity": capacity, "size": 0}))
    }

    fn put(&self, args: PutArgs) -> Result<Value, ToolError> {
        self.with_table(&args.table, |t| {
            check_dimension(&args.table, t, args.embedding.len())?;
            let m = args.metadata;
            let metadata = ContextMetadata {
                workflow_id: m.workflow_id,
                response: m.response,
                model_id: m.model_id,
                input_tokens: m.input_tokens,
                output_tokens: m.output_tokens,
                cost_usd: m.cost_usd,
            };
            t.put(&args.context_id, &args.embedding, metadata).map_err(|e| store_error(&args.table, e))?;
            Ok(json!({"table": args.table, "size": t.len(), "evictions": t.evictions()}))
        })
    }

    fn get(&self, args: GetArgs) -> Result<Value, ToolError> {
        self.with_table(&args.table, |t| {
            Ok(match t.get(&args.context_id) {
                Some(record) => json!({"found": true, "record": record}),
                None => json!({"found": false}),
            })
        })
    }

    fn search(&self, args: SearchArgs) -> Result<Value, ToolError> {
        if args.top_k == 0 {
            return Err(ToolError::Invalid("top_k must be at least 1".into()));
        }
        self.with_table(&args.table, |t| {
            check_dimension(&args.table, t, args.query.len())?;
            Ok(json!(t.search_records(&args.query, args.threshold, args.top_k, args.workflow_id.as_deref())))
        })
    }

    fn save(&self, args: SaveArgs) -> Result<Value, ToolError> {
        let path = confine(&self.cfg.results_root, &args.path)?;
        let (bytes, rows) = self.with_table(&args.table, |t| {
            Ok((t.to_ipc().map_err(|e| store_error(&args.table, e))?, t.len()))
        })?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| ToolError::Io(format!("cannot create {}: {e}", parent.display())))?;
        }
        std::fs::write(&path, bytes).map_err(|e| ToolError::Io(format!("cannot write {}: {e}", path.display())))?;
        Ok(json!({"table": args.table, "path": path, "rows": rows}))
    }

    fn load(&self, args: LoadArgs) -> Result<Value, ToolError> {
        let path = confine(&self.cfg.results_root, &args.path)?;
        let bytes = std::fs::read(&path).map_err(|e| ToolError::Io(format!("cannot read {}: {e}", path.display())))?;
        let mut table = store::from_ipc(&bytes).map_err(|e| store_error(&args.table, e))?;
        if let Some(capacity) = args.capacity {
            table.set_capacity(capacity).map_err(|e| store_error(&args.table, e))?;
        }
        let (rows, dim, capacity) = (table.len(), table.embedding_dim(), table.capacity());
        self.insert_table(&args.table, table)?;
        Ok(json!({"table": args.table, "path": path, "rows": rows, "embedding_dim": dim, "capacity": capacity}))
    }
}

fn check_dimension(table: &str, store: &dyn ContextStore, received: usize) -> Result<(), ToolError> {
    let expected = store.embedding_dim();
    if expected == received {
        Ok(())
    } else {
        Err(ToolError::Dimension { table: table.to_string(), expected, received })
    }
}

fn store_error(table: &str, e: impl ToString) -> ToolError {
    ToolError::Store { table: table.to_string(), reason: e.to_string() }
}

#[tool_router(router = context_router, vis = "pub(crate)")]
impl ArmadaServer {
    #[tool(description = "Create an in-memory ContextTable with a fixed embedding dimension and an optional LRU capacity.")]
    fn context_create(&self, Parameters(args): Parameters<CreateArgs>) -> CallToolResult {
        reply(self.create(args))
    }

    #[tool(description = "Insert or update an entry; returns the table size and the total evictions so far.")]
    fn context_put(&self, Parameters(args): Parameters<PutArgs>) -> CallToolResult {
        reply(self.put(args))
    }

    #[tool(description = "Fetch an entry by context_id; returns {\"found\": false} when absent.")]
    fn context_get(&self, Parameters(args): Parameters<GetArgs>) -> CallToolResult {
        reply(self.get(args))
    }

    #[tool(description = "Cosine similarity search; returns [{context_id, similarity, workflow_id, response}], empty when nothing passes the threshold.")]
    fn context_search(&self, Parameters(args): Parameters<SearchArgs>) -> CallToolResult {
        reply(self.search(args))
    }

    #[tool(description = "Save a table as Arrow IPC to a path under the results root.")]
    fn context_save(&self, Parameters(args): Parameters<SaveArgs>) -> CallToolResult {
        reply(self.save(args))
    }

    #[tool(description = "Load a saved table from a path under the results root into a new table name.")]
    fn context_load(&self, Parameters(args): Parameters<LoadArgs>) -> CallToolResult {
        reply(self.load(args))
    }
}
