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

mod common;

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, FixedSizeListBuilder, Float32Builder, Float64Array, Int64Array, LargeStringArray,
    LargeStringBuilder, StringArray, TimestampMillisecondArray, TimestampSecondArray,
};
use arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use arrow::record_batch::RecordBatch;

use common::run_ranks;
use cylon::simd::{batch_cosine_search, cosine_similarity_f32};
use cylon::CylonContext;
use cylon_armada::context::{Clock, ContextMetadata, ContextTable};

fn make_embedding(dim: usize, seed: u32) -> Vec<f32> {
    let mut v: Vec<f32> = (0..dim)
        .map(|i| ((i as f32 + seed as f32) * 0.1).sin())
        .collect();
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in &mut v {
            *x /= norm;
        }
    }
    v
}

struct FixedClock(i64);

impl Clock for FixedClock {
    fn now_ms(&self) -> i64 {
        self.0
    }
}

fn metadata_with_response(workflow_id: &str, response: &str) -> ContextMetadata {
    ContextMetadata {
        workflow_id: workflow_id.into(),
        response: response.into(),
        ..Default::default()
    }
}

fn response_of(table: &mut ContextTable, context_id: &str) -> Option<String> {
    table.get(context_id).map(|row| {
        row.column(3)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .unwrap()
            .value(0)
            .to_string()
    })
}

fn sorted_ids(table: &mut ContextTable) -> Vec<String> {
    let batch = table.batch().clone();
    let ids = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
    let mut out: Vec<String> = (0..ids.len())
        .map(|i| ids.value(i).to_string())
        .filter(|id| table.get(id).is_some())
        .collect();
    out.sort();
    out.dedup();
    out
}

fn table_with(dim: usize, clock_ms: i64, rows: &[(&str, &str)]) -> ContextTable {
    let mut table = ContextTable::with_clock(dim, Arc::new(FixedClock(clock_ms))).unwrap();
    for (i, (id, response)) in rows.iter().enumerate() {
        table
            .put(id, &make_embedding(dim, i as u32 + 1), metadata_with_response("wf", response))
            .unwrap();
    }
    table
}

fn canonical_fields(dim: i32) -> Vec<Field> {
    vec![
        Field::new("context_id", DataType::Utf8, true),
        Field::new("workflow_id", DataType::Utf8, true),
        Field::new(
            "embedding",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            true,
        ),
        Field::new("response", DataType::LargeUtf8, true),
        Field::new("model_id", DataType::Utf8, true),
        Field::new("input_tokens", DataType::Int64, true),
        Field::new("output_tokens", DataType::Int64, true),
        Field::new("cost_usd", DataType::Float64, true),
        Field::new("created_at", DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())), true),
        Field::new("reuse_count", DataType::Int64, true),
    ]
}

fn canonical_columns(dim: i32) -> Vec<ArrayRef> {
    let mut embedding = FixedSizeListBuilder::new(Float32Builder::new(), dim);
    for _ in 0..dim {
        embedding.values().append_value(0.5);
    }
    embedding.append(true);
    let mut response = LargeStringBuilder::new();
    response.append_value("r");
    vec![
        Arc::new(StringArray::from(vec!["ctx-1"])),
        Arc::new(StringArray::from(vec!["wf"])),
        Arc::new(embedding.finish()),
        Arc::new(response.finish()),
        Arc::new(StringArray::from(vec!["m"])),
        Arc::new(Int64Array::from(vec![1])),
        Arc::new(Int64Array::from(vec![2])),
        Arc::new(Float64Array::from(vec![0.1])),
        Arc::new(TimestampMillisecondArray::from(vec![5]).with_timezone("UTC")),
        Arc::new(Int64Array::from(vec![0])),
    ]
}

fn batch_with_replaced_column(index: usize, field: Field, column: ArrayRef) -> RecordBatch {
    let mut fields = canonical_fields(4);
    let mut columns = canonical_columns(4);
    fields[index] = field;
    columns[index] = column;
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

#[test]
fn test_cosine_identical() {
    let a = vec![1.0, 2.0, 3.0, 4.0];
    assert!((cosine_similarity_f32(&a, &a) - 1.0).abs() < 1e-5);
}

#[test]
fn test_cosine_orthogonal() {
    let a = vec![1.0, 0.0, 0.0, 0.0];
    let b = vec![0.0, 1.0, 0.0, 0.0];
    assert!(cosine_similarity_f32(&a, &b).abs() < 1e-5);
}

#[test]
fn test_cosine_opposite() {
    let a = vec![1.0, 2.0, 3.0];
    let b = vec![-1.0, -2.0, -3.0];
    assert!((cosine_similarity_f32(&a, &b) + 1.0).abs() < 1e-5);
}

#[test]
fn test_cosine_zero_vector() {
    let a = vec![1.0, 2.0, 3.0];
    let b = vec![0.0, 0.0, 0.0];
    assert_eq!(cosine_similarity_f32(&a, &b), 0.0);
}

#[test]
fn test_cosine_large_dim() {
    let a = make_embedding(1024, 42);
    assert!((cosine_similarity_f32(&a, &a) - 1.0).abs() < 1e-4);
}

#[test]
fn test_batch_search_basic() {
    let query = vec![1.0, 0.0, 0.0, 0.0];
    let embeddings = vec![
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.9, 0.1, 0.0, 0.0,
    ];
    let results = batch_cosine_search(&query, &embeddings, 4, 0.5, 10);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].index, 0);
    assert!((results[0].similarity - 1.0).abs() < 1e-5);
    assert_eq!(results[1].index, 2);
}

#[test]
fn test_batch_search_top_k() {
    let query = vec![1.0, 0.0, 0.0, 0.0];
    let embeddings = vec![
        1.0, 0.0, 0.0, 0.0,
        0.9, 0.1, 0.0, 0.0,
        0.8, 0.2, 0.0, 0.0,
    ];
    let results = batch_cosine_search(&query, &embeddings, 4, 0.0, 1);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].index, 0);
}

#[test]
fn test_create_empty() {
    let table = ContextTable::new(256).unwrap();
    assert_eq!(table.len(), 0);
    assert_eq!(table.total_rows(), 0);
    assert_eq!(table.embedding_dim(), 256);
    assert!(table.is_empty());
}

#[test]
fn test_create_invalid_dim() {
    assert!(ContextTable::new(0).is_err());
}

#[test]
fn test_put_and_get() {
    let mut table = ContextTable::new(4).unwrap();
    let emb = make_embedding(4, 1);
    table
        .put(
            "ctx-1",
            &emb,
            ContextMetadata {
                workflow_id: "wf-1".into(),
                response: "Hello".into(),
                model_id: "test".into(),
                ..Default::default()
            },
        )
        .unwrap();

    assert_eq!(table.len(), 1);
    let row = table.get("ctx-1");
    assert!(row.is_some());
    assert_eq!(row.unwrap().num_rows(), 1);
    assert!(table.get("nonexistent").is_none());
}

#[test]
fn test_upsert() {
    let mut table = ContextTable::new(4).unwrap();
    table
        .put("ctx-1", &make_embedding(4, 1), metadata_with_response("", "first"))
        .unwrap();
    table
        .put("ctx-1", &make_embedding(4, 2), metadata_with_response("", "second"))
        .unwrap();

    assert_eq!(table.len(), 1);
    assert_eq!(table.total_rows(), 2);
    assert_eq!(response_of(&mut table, "ctx-1").as_deref(), Some("second"));
}

#[test]
fn test_remove() {
    let mut table = ContextTable::new(4).unwrap();
    table
        .put("ctx-1", &make_embedding(4, 1), ContextMetadata::default())
        .unwrap();

    table.remove("ctx-1").unwrap();
    assert_eq!(table.len(), 0);
    assert_eq!(table.total_rows(), 1);
    assert!(table.get("ctx-1").is_none());
    assert!(table.remove("ctx-1").is_err());
}

#[test]
fn test_compact() {
    let mut table = ContextTable::new(4).unwrap();
    for i in 0..5u32 {
        table
            .put(&format!("ctx-{}", i), &make_embedding(4, i), ContextMetadata::default())
            .unwrap();
    }
    table.remove("ctx-1").unwrap();
    table.remove("ctx-3").unwrap();

    assert_eq!(table.len(), 3);
    assert_eq!(table.total_rows(), 5);

    table.compact().unwrap();
    assert_eq!(table.len(), 3);
    assert_eq!(table.total_rows(), 3);

    assert!(table.get("ctx-0").is_some());
    assert!(table.get("ctx-2").is_some());
    assert!(table.get("ctx-4").is_some());
    assert!(table.get("ctx-1").is_none());
    assert!(table.get("ctx-3").is_none());
}

#[test]
fn test_search() {
    let mut table = ContextTable::new(4).unwrap();
    table.put("ctx-1", &[1.0, 0.0, 0.0, 0.0], ContextMetadata::default()).unwrap();
    table.put("ctx-2", &[0.0, 1.0, 0.0, 0.0], ContextMetadata::default()).unwrap();
    table.put("ctx-3", &[0.9, 0.1, 0.0, 0.0], ContextMetadata::default()).unwrap();

    let results = table.search(&[1.0, 0.0, 0.0, 0.0], 0.5, 10, None);
    assert_eq!(results.len(), 2);
    assert!(results[0].similarity > results[1].similarity);
}

#[test]
fn test_search_skips_tombstoned() {
    let mut table = ContextTable::new(4).unwrap();
    table.put("ctx-1", &[1.0, 0.0, 0.0, 0.0], ContextMetadata::default()).unwrap();
    table.put("ctx-2", &[0.9, 0.1, 0.0, 0.0], ContextMetadata::default()).unwrap();
    table.remove("ctx-1").unwrap();

    let results = table.search(&[1.0, 0.0, 0.0, 0.0], 0.5, 10, None);
    assert_eq!(results.len(), 1);
}

#[test]
fn test_search_workflow_filter() {
    let mut table = ContextTable::new(4).unwrap();
    table
        .put("ctx-1", &[1.0, 0.0, 0.0, 0.0], metadata_with_response("wf-1", ""))
        .unwrap();
    table
        .put("ctx-2", &[0.9, 0.1, 0.0, 0.0], metadata_with_response("wf-2", ""))
        .unwrap();

    let results = table.search(&[1.0, 0.0, 0.0, 0.0], 0.0, 10, Some("wf-1"));
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].context_id, "ctx-1");
}

#[test]
fn test_get_workflow() {
    let mut table = ContextTable::new(4).unwrap();
    let emb = make_embedding(4, 1);
    table.put("ctx-1", &emb, metadata_with_response("wf-1", "")).unwrap();
    table.put("ctx-2", &emb, metadata_with_response("wf-2", "")).unwrap();
    table.put("ctx-3", &emb, metadata_with_response("wf-1", "")).unwrap();

    assert_eq!(table.get_workflow("wf-1").unwrap().num_rows(), 2);
    assert_eq!(table.get_workflow("wf-2").unwrap().num_rows(), 1);
    assert_eq!(table.get_workflow("wf-nonexistent").unwrap().num_rows(), 0);
}

#[test]
fn test_ipc_round_trip() {
    let mut table = ContextTable::new(8).unwrap();
    for i in 0..3u32 {
        table
            .put(
                &format!("ctx-{}", i),
                &make_embedding(8, i),
                ContextMetadata {
                    workflow_id: "wf-1".into(),
                    response: format!("response-{}", i),
                    model_id: "test".into(),
                    input_tokens: 100 + i as i64,
                    output_tokens: 50 + i as i64,
                    cost_usd: 0.001 * (i + 1) as f64,
                },
            )
            .unwrap();
    }

    let data = table.to_ipc().unwrap();
    assert!(!data.is_empty());

    let mut restored = ContextTable::from_ipc(&data).unwrap();
    assert_eq!(restored.len(), 3);
    assert_eq!(restored.embedding_dim(), 8);
    for i in 0..3 {
        assert!(restored.get(&format!("ctx-{}", i)).is_some());
    }
}

#[test]
fn test_dim_mismatch() {
    let mut table = ContextTable::new(4).unwrap();
    assert!(table.put("ctx-1", &[1.0; 8], ContextMetadata::default()).is_err());
}

#[test]
fn put_stamps_created_at_from_the_injected_clock() {
    let mut table = ContextTable::with_clock(4, Arc::new(FixedClock(1_700_000_000_123))).unwrap();
    table.put("ctx-1", &make_embedding(4, 1), ContextMetadata::default()).unwrap();
    let row = table.get("ctx-1").unwrap();
    let created_at = row
        .column(8)
        .as_any()
        .downcast_ref::<TimestampMillisecondArray>()
        .unwrap();
    assert_eq!(created_at.value(0), 1_700_000_000_123);
}

#[test]
fn from_record_batch_accepts_the_canonical_schema() {
    let batch = RecordBatch::try_new(Arc::new(Schema::new(canonical_fields(4))), canonical_columns(4)).unwrap();
    let mut table = ContextTable::from_record_batch(batch).unwrap();
    assert_eq!(table.len(), 1);
    assert_eq!(table.search(&[0.5; 4], 0.9, 1, None)[0].context_id, "ctx-1");
}

#[test]
fn from_record_batch_rejects_large_utf8_context_id() {
    let batch = batch_with_replaced_column(
        0,
        Field::new("context_id", DataType::LargeUtf8, true),
        Arc::new(arrow::array::LargeStringArray::from(vec!["ctx-1"])),
    );
    assert!(ContextTable::from_record_batch(batch).is_err());
}

#[test]
fn from_record_batch_rejects_large_utf8_workflow_id() {
    let batch = batch_with_replaced_column(
        1,
        Field::new("workflow_id", DataType::LargeUtf8, true),
        Arc::new(arrow::array::LargeStringArray::from(vec!["wf"])),
    );
    assert!(ContextTable::from_record_batch(batch).is_err());
}

#[test]
fn from_record_batch_rejects_a_renamed_column() {
    let batch = batch_with_replaced_column(
        4,
        Field::new("model", DataType::Utf8, true),
        Arc::new(StringArray::from(vec!["m"])),
    );
    assert!(ContextTable::from_record_batch(batch).is_err());
}

#[test]
fn from_record_batch_rejects_a_second_resolution_timestamp() {
    let batch = batch_with_replaced_column(
        8,
        Field::new("created_at", DataType::Timestamp(TimeUnit::Second, Some("UTC".into())), true),
        Arc::new(TimestampSecondArray::from(vec![5]).with_timezone("UTC")),
    );
    assert!(ContextTable::from_record_batch(batch).is_err());
}

#[test]
fn search_returns_context_ids() {
    let mut table = ContextTable::new(4).unwrap();
    table.put("ctx-a", &[1.0, 0.0, 0.0, 0.0], ContextMetadata::default()).unwrap();
    table.put("ctx-b", &[0.0, 1.0, 0.0, 0.0], ContextMetadata::default()).unwrap();
    table.put("ctx-c", &[0.9, 0.1, 0.0, 0.0], ContextMetadata::default()).unwrap();

    let ids: Vec<String> = table
        .search(&[1.0, 0.0, 0.0, 0.0], 0.5, 10, None)
        .into_iter()
        .map(|m| m.context_id)
        .collect();
    assert_eq!(ids, vec!["ctx-a".to_string(), "ctx-c".to_string()]);
}

#[test]
fn search_context_ids_stay_correct_after_compact() {
    let mut table = ContextTable::new(4).unwrap();
    table.put("ctx-a", &[0.0, 1.0, 0.0, 0.0], ContextMetadata::default()).unwrap();
    table.put("ctx-b", &[1.0, 0.0, 0.0, 0.0], ContextMetadata::default()).unwrap();
    table.remove("ctx-a").unwrap();
    table.compact().unwrap();

    let results = table.search(&[1.0, 0.0, 0.0, 0.0], 0.5, 10, None);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].context_id, "ctx-b");
}

#[test]
fn search_on_an_empty_table_returns_no_matches() {
    let mut table = ContextTable::new(4).unwrap();
    assert!(table.search(&[1.0, 0.0, 0.0, 0.0], 0.0, 10, None).is_empty());
}

#[test]
fn distributed_ops_without_communicator_are_errors() {
    let ctx = Arc::new(CylonContext::new(true));
    let mut table = table_with(4, 1, &[("ctx-1", "r")]);
    assert!(table.broadcast(&ctx, 0).is_err());
    assert!(table.all_gather(&ctx).is_err());
    assert_eq!(table.len(), 1);
}

#[test]
fn distributed_ops_on_a_local_context_keep_local_rows() {
    let ctx = Arc::new(CylonContext::new(false));
    let mut table = table_with(4, 1, &[("ctx-1", "r")]);
    table.broadcast(&ctx, 0).unwrap();
    table.all_gather(&ctx).unwrap();
    assert_eq!(sorted_ids(&mut table), vec!["ctx-1".to_string()]);
}

#[test]
fn broadcast_world_size_one_keeps_root_rows() {
    let results = run_ranks(vec![table_with(4, 1, &[("ctx-1", "r")])], |_, t, ctx| t.broadcast(ctx, 0));
    for (mut table, result) in results {
        result.unwrap();
        assert_eq!(sorted_ids(&mut table), vec!["ctx-1".to_string()]);
    }
}

#[test]
fn all_gather_world_size_one_keeps_local_rows() {
    let results = run_ranks(vec![table_with(4, 1, &[("ctx-1", "r")])], |_, t, ctx| t.all_gather(ctx));
    for (mut table, result) in results {
        result.unwrap();
        assert_eq!(sorted_ids(&mut table), vec!["ctx-1".to_string()]);
    }
}

#[test]
fn broadcast_world_size_two_replaces_non_root_rows_with_root_rows() {
    let tables = vec![
        table_with(4, 1, &[("ctx-root", "from-root")]),
        table_with(4, 1, &[("ctx-stale", "stale")]),
    ];
    let results = run_ranks(tables, |_, t, ctx| t.broadcast(ctx, 0));
    for (mut table, result) in results {
        result.unwrap();
        assert_eq!(sorted_ids(&mut table), vec!["ctx-root".to_string()]);
        assert_eq!(response_of(&mut table, "ctx-root").as_deref(), Some("from-root"));
    }
}

#[test]
fn broadcast_world_size_two_from_a_non_zero_root() {
    let tables = vec![
        table_with(4, 1, &[("ctx-stale", "stale")]),
        table_with(4, 1, &[("ctx-root", "from-root")]),
    ];
    let results = run_ranks(tables, |_, t, ctx| t.broadcast(ctx, 1));
    for (mut table, result) in results {
        result.unwrap();
        assert_eq!(sorted_ids(&mut table), vec!["ctx-root".to_string()]);
    }
}

#[test]
fn broadcast_world_size_two_from_an_empty_root_clears_non_root() {
    let tables = vec![table_with(4, 1, &[]), table_with(4, 1, &[("ctx-stale", "stale")])];
    let results = run_ranks(tables, |_, t, ctx| t.broadcast(ctx, 0));
    for (mut table, result) in results {
        result.unwrap();
        assert!(sorted_ids(&mut table).is_empty());
    }
}

#[test]
fn broadcast_world_size_two_rejects_an_out_of_range_root() {
    let tables = vec![table_with(4, 1, &[("a", "a")]), table_with(4, 1, &[("b", "b")])];
    let results = run_ranks(tables, |_, t, ctx| t.broadcast(ctx, 5));
    for (_, result) in results {
        assert!(result.is_err());
    }
}

#[test]
fn broadcast_world_size_two_rejects_a_root_with_a_different_dimension() {
    let tables = vec![table_with(8, 1, &[("a", "a")]), table_with(4, 1, &[("b", "b")])];
    let results = run_ranks(tables, |_, t, ctx| t.broadcast(ctx, 0));
    assert!(results[0].1.is_ok());
    assert!(results[1].1.is_err());
}

#[test]
fn all_gather_world_size_two_merges_rows_from_both_ranks() {
    let tables = vec![
        table_with(4, 1, &[("ctx-0", "zero")]),
        table_with(4, 1, &[("ctx-1", "one")]),
    ];
    let results = run_ranks(tables, |_, t, ctx| t.all_gather(ctx));
    for (mut table, result) in results {
        result.unwrap();
        assert_eq!(sorted_ids(&mut table), vec!["ctx-0".to_string(), "ctx-1".to_string()]);
        assert_eq!(table.len(), 2);
    }
}

#[test]
fn all_gather_world_size_two_keeps_the_latest_created_at_for_a_duplicate_id() {
    let tables = vec![
        table_with(4, 200, &[("shared", "rank0-newer")]),
        table_with(4, 100, &[("shared", "rank1-older")]),
    ];
    let results = run_ranks(tables, |_, t, ctx| t.all_gather(ctx));
    for (mut table, result) in results {
        result.unwrap();
        assert_eq!(table.len(), 1);
        assert_eq!(response_of(&mut table, "shared").as_deref(), Some("rank0-newer"));
    }
}

#[test]
fn all_gather_world_size_two_breaks_created_at_ties_by_higher_rank() {
    let tables = vec![
        table_with(4, 100, &[("shared", "rank0")]),
        table_with(4, 100, &[("shared", "rank1")]),
    ];
    let results = run_ranks(tables, |_, t, ctx| t.all_gather(ctx));
    for (mut table, result) in results {
        result.unwrap();
        assert_eq!(response_of(&mut table, "shared").as_deref(), Some("rank1"));
    }
}

#[test]
fn all_gather_world_size_two_with_both_ranks_empty_stays_empty() {
    let tables = vec![table_with(4, 1, &[]), table_with(4, 1, &[])];
    let results = run_ranks(tables, |_, t, ctx| t.all_gather(ctx));
    for (mut table, result) in results {
        result.unwrap();
        assert!(table.is_empty());
        assert!(table.search(&[1.0, 0.0, 0.0, 0.0], 0.0, 10, None).is_empty());
    }
}
