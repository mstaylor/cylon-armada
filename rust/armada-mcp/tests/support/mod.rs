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

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::Path;

use armada_mcp::config::ServerConfig;
use armada_mcp::server::ArmadaServer;
use rmcp::model::{CallToolRequestParams, CallToolResult};
use rmcp::service::RunningService;
use rmcp::{RoleClient, ServiceExt};
use serde_json::Value;

pub fn vars(results_root: &Path) -> BTreeMap<String, String> {
    let root = results_root.to_string_lossy().to_string();
    let conda_exe = std::env::var("CONDA_EXE").unwrap_or_else(|_| "/usr/bin/false".to_string());
    [
        ("ARMADA_RESULTS_ROOT", root.as_str()),
        ("ARMADA_REPO_ROOT", root.as_str()),
        ("ARMADA_CONDA_ENV", "cylon_dev"),
        ("ARMADA_CONDA_PREFIX", "/opt/conda/envs/cylon_dev"),
        ("CONDA_EXE", conda_exe.as_str()),
        ("ARMADA_RANK_BIN", "/usr/bin/true"),
        ("ARMADA_MAX_LOCAL_WORLD_SIZE", "4"),
        ("ARMADA_RANK_TIMEOUT_S", "30"),
        ("ARMADA_DRY_RUN_TIMEOUT_S", "60"),
        ("ARMADA_PLAN_TTL_S", "600"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect()
}

pub fn config(results_root: &Path) -> ServerConfig {
    ServerConfig::resolve(&vars(results_root), None).expect("test config resolves")
}

pub async fn client(results_root: &Path) -> RunningService<RoleClient, ()> {
    client_with(config(results_root)).await
}

pub async fn client_with(cfg: ServerConfig) -> RunningService<RoleClient, ()> {
    client_for(ArmadaServer::new(cfg)).await
}

pub async fn client_for(server: ArmadaServer) -> RunningService<RoleClient, ()> {
    let (server_transport, client_transport) = tokio::io::duplex(1 << 20);
    tokio::spawn(async move {
        let running = server.serve(server_transport).await.expect("server starts");
        running.waiting().await.expect("server task");
    });
    ().serve(client_transport).await.expect("client connects")
}

pub struct Reply {
    pub is_error: bool,
    pub text: String,
}

impl Reply {
    pub fn json(&self) -> Value {
        serde_json::from_str(&self.text)
            .unwrap_or_else(|e| panic!("tool text is not JSON ({e}): {}", self.text))
    }

    pub fn ok(self) -> Value {
        assert!(!self.is_error, "tool returned an error: {}", self.text);
        self.json()
    }

    pub fn err(self) -> String {
        assert!(self.is_error, "tool succeeded but an error was expected: {}", self.text);
        self.text
    }
}

pub async fn call(client: &RunningService<RoleClient, ()>, tool: &str, args: Value) -> Reply {
    try_call(client, tool, args)
        .await
        .unwrap_or_else(|e| panic!("{tool} call failed at the protocol level: {e}"))
}

pub async fn try_call(client: &RunningService<RoleClient, ()>, tool: &str, args: Value) -> Result<Reply, String> {
    let arguments = args.as_object().expect("arguments are a JSON object").clone();
    let result: CallToolResult = client
        .call_tool(CallToolRequestParams::new(tool.to_string()).with_arguments(arguments))
        .await
        .map_err(|e| e.to_string())?;
    let text = result
        .content
        .iter()
        .filter_map(|c| c.as_text().map(|t| t.text.clone()))
        .collect::<Vec<_>>()
        .join("\n");
    Ok(Reply { is_error: result.is_error == Some(true), text })
}
