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
use std::sync::Mutex;

use base64::Engine;
use rmcp::model::{ReadResourceResult, Resource, ResourceContents};
use rmcp::ErrorData as McpError;

use crate::paths::confine;

const ARROW_MIME: &str = "application/vnd.apache.arrow.file";

pub fn file_uri(path: &Path) -> String {
    format!("file://{}", path.display())
}

/// Files this server wrote, exposed as MCP resources.
#[derive(Default)]
pub struct ResourceIndex {
    files: Mutex<BTreeMap<String, PathBuf>>,
}

impl ResourceIndex {
    /// Register every regular file under `dir`.
    pub fn register_tree(&self, dir: &Path) {
        let mut found = Vec::new();
        walk(dir, &mut found);
        if let Ok(mut files) = self.files.lock() {
            for path in found {
                files.insert(file_uri(&path), path);
            }
        }
    }

    pub fn list(&self) -> Vec<Resource> {
        let files = match self.files.lock() {
            Ok(files) => files.clone(),
            Err(_) => return Vec::new(),
        };
        files
            .into_iter()
            .map(|(uri, path)| {
                let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                let resource = Resource::new(uri, name).with_mime_type(mime(&path));
                match std::fs::metadata(&path) {
                    Ok(meta) => resource.with_size(meta.len()),
                    Err(_) => resource,
                }
            })
            .collect()
    }

    pub fn read(&self, uri: &str, results_root: &Path) -> Result<ReadResourceResult, McpError> {
        let path = self
            .files
            .lock()
            .ok()
            .and_then(|files| files.get(uri).cloned())
            .ok_or_else(|| McpError::resource_not_found(format!("no resource {uri}"), None))?;
        let path = confine(results_root, &path).map_err(|e| McpError::invalid_params(e.to_string(), None))?;
        let bytes = std::fs::read(&path)
            .map_err(|e| McpError::resource_not_found(format!("cannot read {}: {e}", path.display()), None))?;
        let contents = if mime(&path) == ARROW_MIME {
            ResourceContents::blob(base64::engine::general_purpose::STANDARD.encode(bytes), uri)
        } else {
            ResourceContents::text(String::from_utf8_lossy(&bytes), uri)
        };
        Ok(ReadResourceResult::new(vec![contents.with_mime_type(mime(&path))]))
    }
}

fn mime(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()) {
        Some("arrow") => ARROW_MIME,
        Some("json") => "application/json",
        Some("jsonl") => "application/jsonl",
        _ => "text/plain",
    }
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else { continue };
        if kind.is_dir() {
            walk(&entry.path(), out);
        } else if kind.is_file() {
            out.push(entry.path());
        }
    }
}
