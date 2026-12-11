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
use std::path::PathBuf;
use std::process::ExitCode;

use armada_mcp::config::ServerConfig;
use armada_mcp::server::ArmadaServer;
use rmcp::ServiceExt;

fn config_path() -> Result<Option<PathBuf>, String> {
    let mut args = std::env::args().skip(1);
    match (args.next().as_deref(), args.next(), args.next()) {
        (None, _, _) => Ok(None),
        (Some("--config"), Some(path), None) => Ok(Some(PathBuf::from(path))),
        _ => Err("usage: armada-mcp [--config <path.toml>]".into()),
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let vars: BTreeMap<String, String> = std::env::vars().collect();
    let cfg = match config_path().and_then(|file| ServerConfig::resolve(&vars, file.as_deref()).map_err(|e| e.to_string())) {
        Ok(cfg) => cfg,
        Err(e) => {
            eprintln!("armada-mcp: {e}");
            return ExitCode::from(2);
        }
    };
    let service = match ArmadaServer::new(cfg).serve(rmcp::transport::stdio()).await {
        Ok(service) => service,
        Err(e) => {
            eprintln!("armada-mcp: cannot start on stdio: {e}");
            return ExitCode::FAILURE;
        }
    };
    match service.waiting().await {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("armada-mcp: {e}");
            ExitCode::FAILURE
        }
    }
}
