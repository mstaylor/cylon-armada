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

use std::fs::File;
use std::path::Path;

use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::FileWriter;
use arrow::record_batch::RecordBatch;

/// Read an Arrow IPC file into one batch.
pub fn read_batch(path: &Path) -> Result<RecordBatch, String> {
    let file = File::open(path).map_err(|e| format!("cannot open input {}: {e}", path.display()))?;
    let reader = FileReader::try_new(file, None)
        .map_err(|e| format!("input {} is not an Arrow IPC file: {e}", path.display()))?;
    let schema = reader.schema();
    let batches = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("cannot read input {}: {e}", path.display()))?;
    arrow::compute::concat_batches(&schema, &batches)
        .map_err(|e| format!("cannot combine batches of {}: {e}", path.display()))
}

/// Write one batch as an Arrow IPC file, creating parent directories.
pub fn write_batch(path: &Path, batch: &RecordBatch) -> Result<u64, String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let file = File::create(path).map_err(|e| format!("cannot create output {}: {e}", path.display()))?;
    let mut writer = FileWriter::try_new(file, &batch.schema())
        .map_err(|e| format!("cannot write output {}: {e}", path.display()))?;
    writer.write(batch).map_err(|e| format!("cannot write output {}: {e}", path.display()))?;
    writer.finish().map_err(|e| format!("cannot finish output {}: {e}", path.display()))?;
    Ok(batch.get_array_memory_size() as u64)
}