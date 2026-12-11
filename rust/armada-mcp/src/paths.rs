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

use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum PathError {
    #[error("path {candidate} resolves outside the results root {root}")]
    Outside { candidate: String, root: String },
    #[error("cannot resolve {path}: {reason}")]
    Unresolvable { path: String, reason: String },
}

/// Resolve `candidate` (relative paths are taken under `root`) and reject it unless
/// it stays under the canonical `root` after following every existing symlink.
pub fn confine(root: &Path, candidate: &Path) -> Result<PathBuf, PathError> {
    let canonical_root = root.canonicalize().map_err(|e| PathError::Unresolvable {
        path: root.display().to_string(),
        reason: e.to_string(),
    })?;
    let joined = if candidate.is_absolute() { candidate.to_path_buf() } else { root.join(candidate) };
    let outside = || PathError::Outside {
        candidate: candidate.display().to_string(),
        root: canonical_root.display().to_string(),
    };

    let mut existing = joined.clone();
    let mut pending: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        if std::fs::symlink_metadata(&existing).is_ok() {
            return Err(outside());
        }
        match existing.file_name() {
            Some(name) => pending.push(name.to_os_string()),
            None => return Err(outside()),
        }
        if !existing.pop() {
            return Err(outside());
        }
    }
    let mut resolved = existing.canonicalize().map_err(|e| PathError::Unresolvable {
        path: existing.display().to_string(),
        reason: e.to_string(),
    })?;
    for part in pending.into_iter().rev() {
        resolved.push(part);
    }
    if resolved.starts_with(&canonical_root) && resolved != canonical_root {
        Ok(resolved)
    } else {
        Err(outside())
    }
}
