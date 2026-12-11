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

use arrow::array::{Array, Float64Array, Int64Array, LargeStringArray, StringArray};
use std::io::Cursor;

use arrow::compute::concat_batches;
use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::FileWriter;
use arrow::record_batch::RecordBatch;
use cylon_armada::context::{ContextMetadata, ContextTable};
use serde::Serialize;

/// One search hit with the fields a caller needs to reuse a stored answer.
#[derive(Debug, Clone, Serialize)]
pub struct SearchRecord {
    pub context_id: String,
    pub similarity: f32,
    pub workflow_id: String,
    pub response: String,
}

/// One stored entry, without its embedding.
#[derive(Debug, Clone, Serialize)]
pub struct ContextRecord {
    pub context_id: String,
    pub workflow_id: String,
    pub response: String,
    pub model_id: String,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cost_usd: f64,
}

/// A named embedding store. `ContextTable` is the native implementation.
pub trait ContextStore: Send {
    fn embedding_dim(&self) -> usize;
    fn put(&mut self, context_id: &str, embedding: &[f32], metadata: ContextMetadata) -> Result<(), String>;
    fn get(&mut self, context_id: &str) -> Option<ContextRecord>;
    fn search_records(&mut self, query: &[f32], threshold: f32, top_k: usize, workflow_id: Option<&str>) -> Vec<SearchRecord>;
    fn remove(&mut self, context_id: &str) -> Result<(), String>;
    fn len(&self) -> usize;
    /// Serialize the live rows as an Arrow IPC file.
    fn to_ipc(&mut self) -> Result<Vec<u8>, String>;
    fn set_capacity(&mut self, capacity: usize) -> Result<(), String>;
    fn capacity(&self) -> usize;
    fn evictions(&self) -> u64;
}

/// Load a native table from an Arrow IPC file, the format `ContextStore::to_ipc` and `armada-rank` write.
pub fn from_ipc(bytes: &[u8]) -> Result<Box<dyn ContextStore>, String> {
    let reader = FileReader::try_new(Cursor::new(bytes), None).map_err(|e| format!("not an Arrow IPC file: {e}"))?;
    let schema = reader.schema();
    let batches = reader.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
    let batch = concat_batches(&schema, &batches).map_err(|e| e.to_string())?;
    ContextTable::from_record_batch(batch)
        .map(|t| Box::new(t) as Box<dyn ContextStore>)
        .map_err(|e| e.to_string())
}

impl ContextStore for ContextTable {
    fn embedding_dim(&self) -> usize {
        ContextTable::embedding_dim(self)
    }

    fn put(&mut self, context_id: &str, embedding: &[f32], metadata: ContextMetadata) -> Result<(), String> {
        ContextTable::put(self, context_id, embedding, metadata).map_err(|e| e.to_string())
    }

    fn get(&mut self, context_id: &str) -> Option<ContextRecord> {
        let row = ContextTable::get(self, context_id)?;
        Some(ContextRecord {
            context_id: context_id.to_string(),
            workflow_id: utf8(&row, "workflow_id", 0),
            response: large_utf8(&row, "response", 0),
            model_id: utf8(&row, "model_id", 0),
            input_tokens: int64(&row, "input_tokens", 0),
            output_tokens: int64(&row, "output_tokens", 0),
            cost_usd: float64(&row, "cost_usd", 0),
        })
    }

    fn search_records(&mut self, query: &[f32], threshold: f32, top_k: usize, workflow_id: Option<&str>) -> Vec<SearchRecord> {
        let hits = self.search(query, threshold, top_k, workflow_id);
        let batch = self.batch();
        hits.into_iter()
            .map(|hit| SearchRecord {
                workflow_id: utf8(batch, "workflow_id", hit.index),
                response: large_utf8(batch, "response", hit.index),
                context_id: hit.context_id,
                similarity: hit.similarity,
            })
            .collect()
    }

    fn remove(&mut self, context_id: &str) -> Result<(), String> {
        ContextTable::remove(self, context_id).map_err(|e| e.to_string())
    }

    fn len(&self) -> usize {
        ContextTable::len(self)
    }

    fn to_ipc(&mut self) -> Result<Vec<u8>, String> {
        self.compact().map_err(|e| e.to_string())?;
        let batch = self.batch().clone();
        let mut buf = Vec::new();
        let mut writer = FileWriter::try_new(&mut buf, &batch.schema()).map_err(|e| e.to_string())?;
        writer.write(&batch).map_err(|e| e.to_string())?;
        writer.finish().map_err(|e| e.to_string())?;
        drop(writer);
        Ok(buf)
    }

    fn set_capacity(&mut self, capacity: usize) -> Result<(), String> {
        ContextTable::set_capacity(self, capacity).map_err(|e| e.to_string())
    }

    fn capacity(&self) -> usize {
        ContextTable::capacity(self)
    }

    fn evictions(&self) -> u64 {
        ContextTable::evictions(self)
    }
}

fn column<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> Option<&'a T> {
    batch.column_by_name(name)?.as_any().downcast_ref::<T>()
}

fn utf8(batch: &RecordBatch, name: &str, row: usize) -> String {
    column::<StringArray>(batch, name)
        .filter(|c| c.is_valid(row))
        .map(|c| c.value(row).to_string())
        .unwrap_or_default()
}

fn large_utf8(batch: &RecordBatch, name: &str, row: usize) -> String {
    column::<LargeStringArray>(batch, name)
        .filter(|c| c.is_valid(row))
        .map(|c| c.value(row).to_string())
        .unwrap_or_default()
}

fn int64(batch: &RecordBatch, name: &str, row: usize) -> i64 {
    column::<Int64Array>(batch, name).filter(|c| c.is_valid(row)).map(|c| c.value(row)).unwrap_or_default()
}

fn float64(batch: &RecordBatch, name: &str, row: usize) -> f64 {
    column::<Float64Array>(batch, name).filter(|c| c.is_valid(row)).map(|c| c.value(row)).unwrap_or_default()
}
