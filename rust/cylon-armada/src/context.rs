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

//! Arrow-native key-value store for embeddings, LLM responses, and metadata.
//!
//! `ContextTable` provides O(1) put/get/remove via a hash index backed by
//! Arrow builders for O(1) amortized inserts at any scale.
//!
//! Internally, data lives in Arrow builders during inserts. When a read
//! operation needs the data (search, get, serialize), the builders are
//! materialized into a RecordBatch. This avoids O(n) copies per insert.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Cursor;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, FixedSizeListArray, FixedSizeListBuilder, Float32Array, Float32Builder,
    Float64Builder, Int64Builder, LargeStringBuilder, StringBuilder, StringArray,
    TimestampMillisecondArray, TimestampMillisecondBuilder,
};
use arrow::compute;
use arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use arrow::ipc::reader::StreamReader;
use arrow::ipc::writer::StreamWriter;
use arrow::record_batch::RecordBatch;

use cylon::error::{Code, CylonError, CylonResult};
use cylon::net::communicator::Communicator;
use cylon::simd::{batch_cosine_search, cosine_similarity_f32};

const CONTEXT_ID_COL: usize = 0;
const WORKFLOW_ID_COL: usize = 1;
const EMBEDDING_COL: usize = 2;
const CREATED_AT_COL: usize = 8;

/// Source of `created_at` timestamps, in milliseconds since the Unix epoch.
pub trait Clock: Send + Sync {
    fn now_ms(&self) -> i64;
}

/// Wall clock: `SystemTime` on native targets, `Date.now()` on `wasm32`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    #[cfg(not(target_arch = "wasm32"))]
    fn now_ms(&self) -> i64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0)
    }

    #[cfg(target_arch = "wasm32")]
    fn now_ms(&self) -> i64 {
        js_sys::Date::now() as i64
    }
}

/// One search hit. `index` is the physical row in the materialized batch and is
/// only valid until the next mutation, compaction or collective.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextMatch {
    pub context_id: String,
    pub index: usize,
    pub similarity: f32,
}

/// Metadata associated with a context entry.
#[derive(Debug, Clone, Default)]
pub struct ContextMetadata {
    pub workflow_id: String,
    pub response: String,
    pub model_id: String,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cost_usd: f64,
}

/// Arrow builders for all columns. Supports O(1) append.
struct Builders {
    context_id: StringBuilder,
    workflow_id: StringBuilder,
    embedding: FixedSizeListBuilder<Float32Builder>,
    response: LargeStringBuilder,
    model_id: StringBuilder,
    input_tokens: Int64Builder,
    output_tokens: Int64Builder,
    cost_usd: Float64Builder,
    created_at: TimestampMillisecondBuilder,
    reuse_count: Int64Builder,
}

impl Builders {
    fn new(embedding_dim: usize) -> Self {
        Self {
            context_id: StringBuilder::new(),
            workflow_id: StringBuilder::new(),
            embedding: FixedSizeListBuilder::new(Float32Builder::new(), embedding_dim as i32),
            response: LargeStringBuilder::new(),
            model_id: StringBuilder::new(),
            input_tokens: Int64Builder::new(),
            output_tokens: Int64Builder::new(),
            cost_usd: Float64Builder::new(),
            created_at: TimestampMillisecondBuilder::new().with_timezone("UTC"),
            reuse_count: Int64Builder::new(),
        }
    }

    fn append(
        &mut self,
        context_id: &str,
        embedding: &[f32],
        metadata: &ContextMetadata,
        created_at_ms: i64,
    ) {
        self.context_id.append_value(context_id);
        self.workflow_id.append_value(&metadata.workflow_id);
        for &v in embedding {
            self.embedding.values().append_value(v);
        }
        self.embedding.append(true);
        self.response.append_value(&metadata.response);
        self.model_id.append_value(&metadata.model_id);
        self.input_tokens.append_value(metadata.input_tokens);
        self.output_tokens.append_value(metadata.output_tokens);
        self.cost_usd.append_value(metadata.cost_usd);
        self.created_at.append_value(created_at_ms);
        self.reuse_count.append_value(0);
    }

    fn finish(&mut self, schema: &Arc<Schema>) -> CylonResult<RecordBatch> {
        let columns: Vec<ArrayRef> = vec![
            Arc::new(self.context_id.finish()),
            Arc::new(self.workflow_id.finish()),
            Arc::new(self.embedding.finish()),
            Arc::new(self.response.finish()),
            Arc::new(self.model_id.finish()),
            Arc::new(self.input_tokens.finish()),
            Arc::new(self.output_tokens.finish()),
            Arc::new(self.cost_usd.finish()),
            Arc::new(self.created_at.finish()),
            Arc::new(self.reuse_count.finish()),
        ];
        RecordBatch::try_new(schema.clone(), columns).map_err(CylonError::Arrow)
    }

}

/// Arrow-native key-value store for embeddings and metadata.
///
/// Uses Arrow builders for O(1) inserts. Data is materialized into a
/// RecordBatch lazily before reads (search, get, serialize). Deleted rows
/// are tracked in a tombstone set. Call [`compact`] to reclaim space.
pub struct ContextTable {
    /// Materialized batch — may be stale if `dirty` is true.
    batch: RecordBatch,
    /// Pending inserts not yet in `batch`.
    builders: Builders,
    /// True if builders have data not yet merged into batch.
    dirty: bool,
    /// context_id → row index in the materialized batch.
    index: HashMap<String, usize>,
    /// Tombstoned row indices.
    deleted: HashSet<usize>,
    /// Number of rows in builders (tracked for index calculation).
    builder_count: usize,
    embedding_dim: usize,
    schema: Arc<Schema>,
    clock: Arc<dyn Clock>,
    capacity: usize,
    evictions: u64,
    recency: Recency,
}

#[derive(Default)]
struct Recency {
    order: VecDeque<(String, u64)>,
    stamps: HashMap<String, u64>,
    next: u64,
}

impl Recency {
    fn touch(&mut self, key: &str) {
        self.next += 1;
        self.stamps.insert(key.to_string(), self.next);
        self.order.push_back((key.to_string(), self.next));
        if self.order.len() > 2 * self.stamps.len() + 16 {
            let stamps = &self.stamps;
            self.order.retain(|(k, g)| stamps.get(k) == Some(g));
        }
    }

    fn forget(&mut self, key: &str) {
        self.stamps.remove(key);
    }

    fn clear(&mut self) {
        self.order.clear();
        self.stamps.clear();
    }

    fn pop_least_recent(&mut self) -> Option<String> {
        while let Some((key, stamp)) = self.order.pop_front() {
            if self.stamps.get(&key) == Some(&stamp) {
                self.stamps.remove(&key);
                return Some(key);
            }
        }
        None
    }
}

fn make_schema(embedding_dim: usize) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("context_id", DataType::Utf8, true),
        Field::new("workflow_id", DataType::Utf8, true),
        Field::new(
            "embedding",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                embedding_dim as i32,
            ),
            true,
        ),
        Field::new("response", DataType::LargeUtf8, true),
        Field::new("model_id", DataType::Utf8, true),
        Field::new("input_tokens", DataType::Int64, true),
        Field::new("output_tokens", DataType::Int64, true),
        Field::new("cost_usd", DataType::Float64, true),
        Field::new(
            "created_at",
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
            true,
        ),
        Field::new("reuse_count", DataType::Int64, true),
    ]))
}

impl ContextTable {
    /// Create an empty ContextTable with the given embedding dimension, stamped by [`SystemClock`].
    pub fn new(embedding_dim: usize) -> CylonResult<Self> {
        Self::with_clock(embedding_dim, Arc::new(SystemClock))
    }

    /// Create an empty ContextTable whose `created_at` values come from `clock`.
    pub fn with_clock(embedding_dim: usize, clock: Arc<dyn Clock>) -> CylonResult<Self> {
        if embedding_dim == 0 {
            return Err(CylonError::Invalid(
                "embedding_dim must be positive".into(),
            ));
        }
        let schema = make_schema(embedding_dim);
        let batch = RecordBatch::new_empty(schema.clone());
        Ok(Self {
            batch,
            builders: Builders::new(embedding_dim),
            dirty: false,
            index: HashMap::new(),
            deleted: HashSet::new(),
            builder_count: 0,
            embedding_dim,
            schema,
            clock,
            capacity: 0,
            evictions: 0,
            recency: Recency::default(),
        })
    }

    /// Create an empty ContextTable holding at most `capacity` live entries; 0 means unbounded.
    pub fn with_capacity(embedding_dim: usize, capacity: usize) -> CylonResult<Self> {
        let mut table = Self::new(embedding_dim)?;
        table.capacity = capacity;
        Ok(table)
    }

    /// Set the live-entry bound, evicting least recently used entries down to it; 0 means unbounded.
    pub fn set_capacity(&mut self, capacity: usize) -> CylonResult<()> {
        self.capacity = capacity;
        self.enforce_capacity()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Entries evicted by the capacity bound since this table was created or loaded.
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Reconstruct from a RecordBatch, stamped by [`SystemClock`] for later puts.
    pub fn from_record_batch(batch: RecordBatch) -> CylonResult<Self> {
        Self::from_record_batch_with_clock(batch, Arc::new(SystemClock))
    }

    /// Reconstruct from a RecordBatch. Every column name and type must match the
    /// ContextTable schema; any mismatch is an error rather than a later panic.
    pub fn from_record_batch_with_clock(
        batch: RecordBatch,
        clock: Arc<dyn Clock>,
    ) -> CylonResult<Self> {
        let dim = embedding_dim_of(&batch)?;
        let schema = make_schema(dim);
        let batch = conform_to_schema(batch, &schema, dim)?;
        let mut table = Self {
            batch,
            builders: Builders::new(dim),
            dirty: false,
            index: HashMap::new(),
            deleted: HashSet::new(),
            builder_count: 0,
            embedding_dim: dim,
            schema,
            clock,
            capacity: 0,
            evictions: 0,
            recency: Recency::default(),
        };
        table.rebuild_index(DuplicateResolution::LastRow);
        table.reset_recency_in_row_order();
        Ok(table)
    }

    /// Insert or update a context entry. O(1).
    pub fn put(
        &mut self,
        context_id: &str,
        embedding: &[f32],
        metadata: ContextMetadata,
    ) -> CylonResult<()> {
        if embedding.len() != self.embedding_dim {
            return Err(CylonError::Invalid(format!(
                "embedding dim mismatch: expected {}, got {}",
                self.embedding_dim,
                embedding.len()
            )));
        }

        if let Some(&old_idx) = self.index.get(context_id) {
            self.deleted.insert(old_idx);
            self.index.remove(context_id);
        }

        let created_at_ms = self.clock.now_ms();
        self.builders.append(context_id, embedding, &metadata, created_at_ms);
        let new_idx = self.batch.num_rows() + self.builder_count;
        self.index.insert(context_id.to_string(), new_idx);
        self.builder_count += 1;
        self.dirty = true;
        self.recency.touch(context_id);
        self.enforce_capacity()
    }

    /// Retrieve a single row by context_id. O(1).
    pub fn get(&mut self, context_id: &str) -> Option<RecordBatch> {
        if !self.index.contains_key(context_id) {
            return None;
        }
        if self.materialize_if_dirty().is_err() {
            return None;
        }
        let row = self
            .index
            .get(context_id)
            .map(|&idx| self.batch.slice(idx, 1));
        if row.is_some() {
            self.recency.touch(context_id);
        }
        row
    }

    /// Mark a row as deleted. O(1).
    pub fn remove(&mut self, context_id: &str) -> CylonResult<()> {
        match self.index.remove(context_id) {
            Some(idx) => {
                self.deleted.insert(idx);
                self.recency.forget(context_id);
                Ok(())
            }
            None => Err(CylonError::Generic {
                code: cylon::error::Code::KeyError,
                message: format!("context_id not found: {}", context_id),
            }),
        }
    }

    /// Cosine similarity search over live rows, highest similarity first.
    /// A non-empty result marks its top hit as most recently used.
    pub fn search(
        &mut self,
        query: &[f32],
        threshold: f32,
        top_k: usize,
        workflow_id: Option<&str>,
    ) -> Vec<ContextMatch> {
        let results = self.search_rows(query, threshold, top_k, workflow_id);
        if let Some(top) = results.first() {
            self.recency.touch(&top.context_id);
        }
        results
    }

    fn search_rows(
        &mut self,
        query: &[f32],
        threshold: f32,
        top_k: usize,
        workflow_id: Option<&str>,
    ) -> Vec<ContextMatch> {
        if self.materialize_if_dirty().is_err() {
            return vec![];
        }

        if self.batch.num_rows() == 0 || query.len() != self.embedding_dim {
            return vec![];
        }

        let embedding_col = self
            .batch
            .column(EMBEDDING_COL)
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        let values = embedding_col
            .values()
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        let data = values.values();
        let id_col = self
            .batch
            .column(CONTEXT_ID_COL)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let to_match = |index: usize, similarity: f32| ContextMatch {
            context_id: id_col.value(index).to_string(),
            index,
            similarity,
        };

        if self.deleted.is_empty() && workflow_id.is_none() {
            return batch_cosine_search(query, data, self.embedding_dim, threshold, top_k)
                .into_iter()
                .map(|r| to_match(r.index, r.similarity))
                .collect();
        }

        let wf_col = workflow_id.map(|_| {
            self.batch
                .column(WORKFLOW_ID_COL)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
        });

        let dim = self.embedding_dim;
        let mut results: Vec<ContextMatch> = Vec::new();
        for i in 0..self.batch.num_rows() {
            if self.deleted.contains(&i) {
                continue;
            }
            if let (Some(wf_array), Some(wf_filter)) = (wf_col, workflow_id) {
                if wf_array.is_null(i) || wf_array.value(i) != wf_filter {
                    continue;
                }
            }
            let row = &data[i * dim..(i + 1) * dim];
            let sim = cosine_similarity_f32(query, row);
            if sim >= threshold {
                results.push(to_match(i, sim));
            }
        }
        results.sort_by(|a, b| b.similarity.total_cmp(&a.similarity));
        results.truncate(top_k);
        results
    }

    /// Retrieve all rows for a given workflow_id.
    pub fn get_workflow(&mut self, workflow_id: &str) -> CylonResult<RecordBatch> {
        self.materialize_if_dirty()?;

        let wf_col = self
            .batch
            .column(WORKFLOW_ID_COL)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let indices: Vec<u64> = (0..self.batch.num_rows())
            .filter(|&i| {
                !self.deleted.contains(&i)
                    && !wf_col.is_null(i)
                    && wf_col.value(i) == workflow_id
            })
            .map(|i| i as u64)
            .collect();
        let idx_array = arrow::array::UInt64Array::from(indices);
        let columns: Vec<ArrayRef> = (0..self.batch.num_columns())
            .map(|c| compute::take(self.batch.column(c), &idx_array, None).unwrap())
            .collect();
        RecordBatch::try_new(self.batch.schema(), columns).map_err(CylonError::Arrow)
    }

    /// Number of active (non-deleted) rows.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Total rows including tombstoned.
    pub fn total_rows(&self) -> usize {
        self.batch.num_rows() + self.builder_count
    }

    /// The underlying RecordBatch (materializes if dirty).
    pub fn batch(&mut self) -> &RecordBatch {
        let _ = self.materialize_if_dirty();
        &self.batch
    }

    pub fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }

    /// Remove tombstoned rows and rebuild.
    pub fn compact(&mut self) -> CylonResult<()> {
        self.materialize_if_dirty()?;

        if self.deleted.is_empty() {
            return Ok(());
        }
        let keep: Vec<u64> = (0..self.batch.num_rows() as u64)
            .filter(|i| !self.deleted.contains(&(*i as usize)))
            .collect();
        let idx_array = arrow::array::UInt64Array::from(keep);
        let columns: Vec<ArrayRef> = (0..self.batch.num_columns())
            .map(|c| compute::take(self.batch.column(c), &idx_array, None).unwrap())
            .collect();
        self.batch =
            RecordBatch::try_new(self.batch.schema(), columns).map_err(CylonError::Arrow)?;
        self.rebuild_index(DuplicateResolution::LastRow);
        Ok(())
    }

    /// Serialize to Arrow IPC. Filters tombstoned rows.
    pub fn to_ipc(&mut self) -> CylonResult<Vec<u8>> {
        self.materialize_if_dirty()?;

        let batch_to_write = if self.deleted.is_empty() {
            self.batch.clone()
        } else {
            let keep: Vec<u64> = (0..self.batch.num_rows() as u64)
                .filter(|i| !self.deleted.contains(&(*i as usize)))
                .collect();
            let idx_array = arrow::array::UInt64Array::from(keep);
            let columns: Vec<ArrayRef> = (0..self.batch.num_columns())
                .map(|c| compute::take(self.batch.column(c), &idx_array, None).unwrap())
                .collect();
            RecordBatch::try_new(self.batch.schema(), columns).map_err(CylonError::Arrow)?
        };

        let mut buf = Vec::new();
        {
            let mut writer =
                StreamWriter::try_new(&mut buf, &batch_to_write.schema())
                    .map_err(CylonError::Arrow)?;
            writer
                .write(&batch_to_write)
                .map_err(CylonError::Arrow)?;
            writer.finish().map_err(CylonError::Arrow)?;
        }
        Ok(buf)
    }

    /// Deserialize from Arrow IPC.
    pub fn from_ipc(data: &[u8]) -> CylonResult<Self> {
        let cursor = Cursor::new(data);
        let mut reader = StreamReader::try_new(cursor, None).map_err(CylonError::Arrow)?;
        let batch = reader
            .next()
            .ok_or_else(|| CylonError::Invalid("empty IPC stream".into()))?
            .map_err(CylonError::Arrow)?;
        Self::from_record_batch(batch)
    }

    /// Replace every rank's state with the live rows of `root`.
    ///
    /// Non-root ranks contribute nothing and discard their local rows, including
    /// unflushed puts. A root outside `[0, world_size)` or a root table with a
    /// different embedding dimension is an error. On a local (non-distributed)
    /// context this is a no-op; on a distributed context without a communicator
    /// it is an error.
    pub fn broadcast(
        &mut self,
        ctx: &Arc<cylon::CylonContext>,
        root: i32,
    ) -> CylonResult<()> {
        let comm = match communicator_for(ctx, "broadcast")? {
            Some(c) => c,
            None => return Ok(()),
        };
        let rank = comm.get_rank();
        let world_size = comm.get_world_size();
        if root < 0 || root >= world_size {
            return Err(CylonError::new(
                Code::InvalidArgument,
                format!(
                    "ContextTable::broadcast on rank {} of {}: root {} is out of range",
                    rank, world_size, root
                ),
            ));
        }

        let mut table = if rank == root {
            self.compact()?;
            Some(cylon::Table::from_record_batch(ctx.clone(), self.batch.clone())?)
        } else {
            None
        };
        comm.bcast(&mut table, root, ctx.clone())?;

        if rank != root {
            let received: &[RecordBatch] = table.as_ref().map(|t| t.batches()).unwrap_or(&[]);
            let merged = self.conform_received(received).map_err(|e| {
                CylonError::new(
                    Code::Invalid,
                    format!(
                        "ContextTable::broadcast on rank {} of {} from root {}: {}",
                        rank, world_size, root, e
                    ),
                )
            })?;
            self.replace_batch(merged, DuplicateResolution::LastRow);
        }
        self.reset_recency_in_row_order();
        self.enforce_capacity()
    }

    /// Every rank contributes its live rows and every rank receives the union.
    ///
    /// Last-writer semantics: when several rows share a `context_id`, the row with
    /// the greatest `created_at` wins, and a tie goes to the row from the higher
    /// rank. All ranks apply the same rule to the same gathered rows, so they end
    /// with identical state. On a local (non-distributed) context this is a no-op;
    /// on a distributed context without a communicator it is an error.
    pub fn all_gather(&mut self, ctx: &Arc<cylon::CylonContext>) -> CylonResult<()> {
        let comm = match communicator_for(ctx, "all_gather")? {
            Some(c) => c,
            None => return Ok(()),
        };

        self.compact()?;
        let local = cylon::Table::from_record_batch(ctx.clone(), self.batch.clone())?;
        let gathered = comm.all_gather(&local, ctx.clone())?;

        let received: Vec<RecordBatch> = gathered
            .iter()
            .flat_map(|t| t.batches().iter().cloned())
            .collect();
        let merged = self.conform_received(&received).map_err(|e| {
            CylonError::new(
                Code::Invalid,
                format!(
                    "ContextTable::all_gather on rank {} of {}: {}",
                    comm.get_rank(),
                    comm.get_world_size(),
                    e
                ),
            )
        })?;
        self.replace_batch(merged, DuplicateResolution::LatestCreatedAt);
        self.compact()?;
        self.reset_recency_in_row_order();
        self.enforce_capacity()
    }

    fn reset_recency_in_row_order(&mut self) {
        self.recency.clear();
        let mut live: Vec<(usize, String)> =
            self.index.iter().map(|(k, &i)| (i, k.clone())).collect();
        live.sort_unstable_by_key(|(i, _)| *i);
        for (_, key) in live {
            self.recency.touch(&key);
        }
    }

    fn enforce_capacity(&mut self) -> CylonResult<()> {
        if self.capacity == 0 {
            return Ok(());
        }
        while self.index.len() > self.capacity {
            let Some(victim) = self.recency.pop_least_recent() else {
                break;
            };
            if let Some(idx) = self.index.remove(&victim) {
                self.deleted.insert(idx);
                self.evictions += 1;
            }
        }
        if !self.deleted.is_empty() && self.deleted.len() >= self.index.len() {
            self.compact()?;
        }
        Ok(())
    }

    fn conform_received(&self, batches: &[RecordBatch]) -> CylonResult<RecordBatch> {
        let conformed = batches
            .iter()
            .map(|b| {
                let dim = embedding_dim_of(b)?;
                if dim != self.embedding_dim {
                    return Err(CylonError::Invalid(format!(
                        "received embedding dimension {} but this table has {}",
                        dim, self.embedding_dim
                    )));
                }
                conform_to_schema(b.clone(), &self.schema, dim)
            })
            .collect::<CylonResult<Vec<_>>>()?;
        if conformed.is_empty() {
            return Ok(RecordBatch::new_empty(self.schema.clone()));
        }
        arrow::compute::concat_batches(&self.schema, &conformed).map_err(CylonError::Arrow)
    }

    fn replace_batch(&mut self, batch: RecordBatch, resolution: DuplicateResolution) {
        self.batch = batch;
        self.builders = Builders::new(self.embedding_dim);
        self.builder_count = 0;
        self.dirty = false;
        self.rebuild_index(resolution);
    }

    /// Flush builders into the main batch. Called before any read.
    fn materialize_if_dirty(&mut self) -> CylonResult<()> {
        if !self.dirty || self.builder_count == 0 {
            return Ok(());
        }

        let new_batch = self.builders.finish(&self.schema)?;
        if self.batch.num_rows() == 0 {
            self.batch = new_batch;
        } else {
            self.batch = arrow::compute::concat_batches(
                &self.schema,
                &[self.batch.clone(), new_batch],
            )
            .map_err(CylonError::Arrow)?;
        }

        self.builders = Builders::new(self.embedding_dim);
        self.builder_count = 0;
        self.dirty = false;
        Ok(())
    }

    fn rebuild_index(&mut self, resolution: DuplicateResolution) {
        self.index.clear();
        self.deleted.clear();
        let id_col = self
            .batch
            .column(CONTEXT_ID_COL)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let created_at = self
            .batch
            .column(CREATED_AT_COL)
            .as_any()
            .downcast_ref::<TimestampMillisecondArray>()
            .unwrap();
        let created_at_of = |i: usize| {
            if created_at.is_null(i) {
                i64::MIN
            } else {
                created_at.value(i)
            }
        };
        for i in 0..id_col.len() {
            if id_col.is_null(i) {
                self.deleted.insert(i);
                continue;
            }
            let key = id_col.value(i);
            let winner = match self.index.get(key) {
                None => i,
                Some(&previous) => {
                    let later_row_wins = match resolution {
                        DuplicateResolution::LastRow => true,
                        DuplicateResolution::LatestCreatedAt => {
                            created_at_of(i) >= created_at_of(previous)
                        }
                    };
                    if later_row_wins {
                        self.deleted.insert(previous);
                        i
                    } else {
                        self.deleted.insert(i);
                        previous
                    }
                }
            };
            self.index.insert(key.to_string(), winner);
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum DuplicateResolution {
    LastRow,
    LatestCreatedAt,
}

fn communicator_for(
    ctx: &Arc<cylon::CylonContext>,
    operation: &str,
) -> CylonResult<Option<Arc<dyn Communicator>>> {
    match ctx.get_communicator() {
        Some(comm) => Ok(Some(comm)),
        None if ctx.is_distributed() => Err(CylonError::new(
            Code::InvalidState,
            format!(
                "ContextTable::{} on rank {} of {}: the context is distributed but has no communicator",
                operation,
                ctx.get_rank(),
                ctx.get_world_size()
            ),
        )),
        None => Ok(None),
    }
}

fn embedding_dim_of(batch: &RecordBatch) -> CylonResult<usize> {
    let expected_columns = make_schema(1).fields().len();
    if batch.num_columns() != expected_columns {
        return Err(CylonError::Invalid(format!(
            "expected {} columns, got {}",
            expected_columns,
            batch.num_columns()
        )));
    }
    match batch.schema().field(EMBEDDING_COL).data_type() {
        DataType::FixedSizeList(inner, size) if inner.data_type() == &DataType::Float32 && *size > 0 => {
            Ok(*size as usize)
        }
        other => Err(CylonError::Invalid(format!(
            "column 'embedding' must be FixedSizeList<Float32> with a positive size, got {:?}",
            other
        ))),
    }
}

fn conform_to_schema(batch: RecordBatch, schema: &Arc<Schema>, dim: usize) -> CylonResult<RecordBatch> {
    let actual = batch.schema();
    for (position, (expected, found)) in schema.fields().iter().zip(actual.fields().iter()).enumerate() {
        if expected.name() != found.name() {
            return Err(CylonError::Invalid(format!(
                "column {} must be named '{}', got '{}'",
                position,
                expected.name(),
                found.name()
            )));
        }
        if position != EMBEDDING_COL && expected.data_type() != found.data_type() {
            return Err(CylonError::Invalid(format!(
                "column '{}' must be {:?}, got {:?}",
                expected.name(),
                expected.data_type(),
                found.data_type()
            )));
        }
    }

    let embedding = batch
        .column(EMBEDDING_COL)
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| CylonError::Invalid("column 'embedding' is not a FixedSizeListArray".into()))?;
    let item_field = match schema.field(EMBEDDING_COL).data_type() {
        DataType::FixedSizeList(item, _) => item.clone(),
        _ => unreachable!("make_schema always builds a FixedSizeList embedding column"),
    };
    let embedding = FixedSizeListArray::try_new(
        item_field,
        dim as i32,
        embedding.values().clone(),
        embedding.nulls().cloned(),
    )
    .map_err(CylonError::Arrow)?;

    let mut columns = batch.columns().to_vec();
    columns[EMBEDDING_COL] = Arc::new(embedding);
    RecordBatch::try_new(schema.clone(), columns).map_err(CylonError::Arrow)
}