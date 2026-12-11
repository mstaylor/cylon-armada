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
use std::time::Duration;

use redis::Commands;

/// Outcome of deleting one run's Redis keys.
#[derive(Debug, Clone)]
pub enum Cleanup {
    Skipped(String),
    Deleted(u64),
    Failed(String),
}

fn glob_escape(s: &str) -> String {
    s.chars()
        .flat_map(|c| match c {
            '*' | '?' | '[' | ']' | '\\' => vec!['\\', c],
            c => vec![c],
        })
        .collect()
}

/// Key patterns Cylon's communicator writes for `comm_name`: rank counters and direct Redis addresses.
pub fn patterns(namespace: Option<&str>, comm_name: &str) -> Vec<String> {
    let comm = glob_escape(comm_name);
    let mut out = vec![format!("{comm}:*")];
    if let Some(ns) = namespace.filter(|ns| !ns.is_empty()) {
        out.push(format!("{}:{comm}:*", glob_escape(ns)));
    }
    out
}

/// Delete only keys matching `patterns`; skipped when the passthrough env names no Redis.
pub async fn delete_run_keys(env: &BTreeMap<String, String>, comm_name: &str, timeout: Duration) -> Cleanup {
    let (Some(host), Some(port)) = (env.get("REDIS_HOST"), env.get("REDIS_PORT")) else {
        return Cleanup::Skipped("REDIS_HOST and REDIS_PORT are not in the passthrough env".into());
    };
    let url = format!("redis://{host}:{port}/");
    let patterns = patterns(env.get("CYLON_REDIS_NAMESPACE").map(String::as_str), comm_name);
    let work = tokio::task::spawn_blocking(move || -> Result<u64, String> {
        let client = redis::Client::open(url.as_str()).map_err(|e| e.to_string())?;
        let mut conn = client.get_connection_with_timeout(timeout).map_err(|e| e.to_string())?;
        conn.set_read_timeout(Some(timeout)).map_err(|e| e.to_string())?;
        conn.set_write_timeout(Some(timeout)).map_err(|e| e.to_string())?;
        let mut deleted = 0u64;
        for pattern in &patterns {
            let keys: Vec<String> = conn.scan_match::<_, String>(pattern).map_err(|e| e.to_string())?.collect();
            if !keys.is_empty() {
                deleted += conn.del::<_, u64>(&keys).map_err(|e| e.to_string())?;
            }
        }
        Ok(deleted)
    });
    match work.await {
        Ok(Ok(n)) => Cleanup::Deleted(n),
        Ok(Err(e)) => Cleanup::Failed(format!("{host}:{port}: {e}")),
        Err(e) => Cleanup::Failed(e.to_string()),
    }
}
