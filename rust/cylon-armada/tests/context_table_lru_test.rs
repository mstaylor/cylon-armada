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

use std::collections::BTreeSet;

use arrow::array::{Array, StringArray};

use common::run_ranks;
use cylon_armada::context::{ContextMetadata, ContextTable};

const DIM: usize = 8;

fn basis(i: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    v[i % DIM] = 1.0;
    v
}

fn spread(seed: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..DIM).map(|i| ((i + 3 * seed) as f32 * 0.7).sin() + 0.01).collect();
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn put(table: &mut ContextTable, id: &str, embedding: Vec<f32>) {
    table.put(id, &embedding, ContextMetadata::default()).unwrap();
}

fn fill(table: &mut ContextTable, names: &[&str]) {
    for (i, name) in names.iter().enumerate() {
        put(table, name, basis(i));
    }
}

fn live_ids(table: &mut ContextTable) -> BTreeSet<String> {
    let batch = table.batch().clone();
    let ids = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
    (0..ids.len())
        .filter(|&i| !ids.is_null(i))
        .map(|i| ids.value(i).to_string())
        .filter(|id| table.get(id).is_some())
        .collect()
}

fn set(ids: &[&str]) -> BTreeSet<String> {
    ids.iter().map(|s| s.to_string()).collect()
}

#[test]
fn test_default_table_is_unbounded() {
    let mut table = ContextTable::new(DIM).unwrap();
    for i in 0..50 {
        put(&mut table, &format!("c{i}"), spread(i));
    }
    assert_eq!(table.capacity(), 0);
    assert_eq!(table.len(), 50);
    assert_eq!(table.evictions(), 0);
}

#[test]
fn test_insert_past_capacity_evicts_least_recently_used() {
    let mut table = ContextTable::with_capacity(DIM, 3).unwrap();
    fill(&mut table, &["a", "b", "c", "d"]);
    assert_eq!(table.len(), 3);
    assert_eq!(table.evictions(), 1);
    assert!(table.get("a").is_none());
    for k in ["b", "c", "d"] {
        assert!(table.get(k).is_some(), "{k} should be live");
    }
}

#[test]
fn test_get_refreshes_recency() {
    let mut table = ContextTable::with_capacity(DIM, 3).unwrap();
    fill(&mut table, &["a", "b", "c"]);
    table.get("a");
    put(&mut table, "d", basis(3));
    assert!(table.get("b").is_none());
    assert!(table.get("a").is_some());
}

#[test]
fn test_search_hit_refreshes_recency_of_top_result() {
    let mut table = ContextTable::with_capacity(DIM, 3).unwrap();
    fill(&mut table, &["a", "b", "c"]);
    let hits = table.search(&basis(0), 0.9, 1, None);
    assert_eq!(hits.len(), 1);
    put(&mut table, "d", basis(3));
    assert!(table.get("a").is_some());
    assert!(table.get("b").is_none());
}

#[test]
fn test_search_miss_does_not_refresh_recency() {
    let mut table = ContextTable::with_capacity(DIM, 3).unwrap();
    fill(&mut table, &["a", "b", "c"]);
    assert!(table.search(&basis(5), 0.9, 1, None).is_empty());
    put(&mut table, "d", basis(3));
    assert!(table.get("a").is_none());
}

#[test]
fn test_updating_existing_key_refreshes_without_evicting() {
    let mut table = ContextTable::with_capacity(DIM, 3).unwrap();
    fill(&mut table, &["a", "b", "c"]);
    put(&mut table, "a", basis(0));
    assert_eq!(table.len(), 3);
    assert_eq!(table.evictions(), 0);
    put(&mut table, "d", basis(3));
    assert!(table.get("b").is_none());
    assert!(table.get("a").is_some());
}

#[test]
fn test_remove_frees_a_slot() {
    let mut table = ContextTable::with_capacity(DIM, 2).unwrap();
    fill(&mut table, &["a", "b"]);
    table.remove("a").unwrap();
    put(&mut table, "c", basis(2));
    assert_eq!(table.evictions(), 0);
    assert_eq!(table.len(), 2);
}

#[test]
fn test_capacity_one_keeps_only_latest() {
    let mut table = ContextTable::with_capacity(DIM, 1).unwrap();
    fill(&mut table, &["a", "b", "c"]);
    assert_eq!(table.len(), 1);
    assert_eq!(table.evictions(), 2);
    assert_eq!(live_ids(&mut table), set(&["c"]));
}

#[test]
fn test_stored_rows_stay_bounded_under_churn() {
    let capacity = 4;
    let mut table = ContextTable::with_capacity(DIM, capacity).unwrap();
    for i in 0..100 {
        put(&mut table, &format!("c{i}"), spread(i));
    }
    assert_eq!(table.len(), capacity);
    assert_eq!(table.evictions(), (100 - capacity) as u64);
    assert!(table.total_rows() <= 2 * capacity);
    let expected: BTreeSet<String> = (96..100).map(|i| format!("c{i}")).collect();
    assert_eq!(live_ids(&mut table), expected);
}

#[test]
fn test_search_never_returns_evicted_entries() {
    let mut table = ContextTable::with_capacity(DIM, 2).unwrap();
    fill(&mut table, &["a", "b", "c"]);
    assert!(table.search(&basis(0), 0.5, 5, None).is_empty());
}

#[test]
fn test_search_results_map_to_live_rows_after_compaction() {
    let mut table = ContextTable::with_capacity(DIM, 3).unwrap();
    fill(&mut table, &["a", "b", "c", "d", "e", "f", "g"]);
    let hits = table.search(&basis(6), 0.9, 1, None);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].context_id, "g");
    let batch = table.batch().clone();
    let ids = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
    assert_eq!(ids.value(hits[0].index), "g");
}

#[test]
fn test_setting_capacity_on_loaded_table_keeps_most_recent_rows() {
    let mut source = ContextTable::new(DIM).unwrap();
    let names: Vec<String> = (0..6).map(|i| format!("c{i}")).collect();
    let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    fill(&mut source, &refs);
    let mut table = ContextTable::from_ipc(&source.to_ipc().unwrap()).unwrap();
    assert_eq!(table.capacity(), 0);
    table.set_capacity(2).unwrap();
    assert_eq!(table.len(), 2);
    assert_eq!(table.evictions(), 4);
    assert_eq!(live_ids(&mut table), set(&["c4", "c5"]));
}

#[test]
fn test_shrinking_capacity_evicts_down_to_new_bound() {
    let mut table = ContextTable::with_capacity(DIM, 5).unwrap();
    fill(&mut table, &["a", "b", "c", "d", "e"]);
    table.get("a");
    table.set_capacity(2).unwrap();
    assert_eq!(live_ids(&mut table), set(&["e", "a"]));
}

#[test]
fn test_ipc_round_trip_contains_only_live_rows() {
    let mut table = ContextTable::with_capacity(DIM, 2).unwrap();
    fill(&mut table, &["a", "b", "c"]);
    let mut restored = ContextTable::from_ipc(&table.to_ipc().unwrap()).unwrap();
    assert_eq!(restored.len(), 2);
    let batch = restored.batch().clone();
    let ids = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
    let all: BTreeSet<String> = (0..ids.len()).map(|i| ids.value(i).to_string()).collect();
    assert_eq!(all, set(&["b", "c"]));
}

#[test]
fn capacity_is_unsigned_so_zero_means_unbounded() {
    let mut table = ContextTable::with_capacity(DIM, 0).unwrap();
    for i in 0..100 {
        put(&mut table, &format!("c{i}"), spread(i));
    }
    assert_eq!(table.len(), 100);
    assert_eq!(table.evictions(), 0);
}

#[test]
fn broadcast_rebuilds_recency_in_row_order_then_enforces_capacity() {
    let mut root = ContextTable::new(DIM).unwrap();
    fill(&mut root, &["r0", "r1", "r2", "r3", "r4"]);
    let receiver = ContextTable::with_capacity(DIM, 3).unwrap();
    let results = run_ranks(vec![root, receiver], |_, table, ctx| table.broadcast(ctx, 0));
    let mut tables: Vec<ContextTable> = results
        .into_iter()
        .map(|(t, r)| {
            r.unwrap();
            t
        })
        .collect();
    let receiver = &mut tables[1];
    assert_eq!(receiver.capacity(), 3);
    assert_eq!(receiver.evictions(), 2);
    assert_eq!(live_ids(receiver), set(&["r2", "r3", "r4"]));
}

#[test]
fn all_gather_rebuilds_recency_then_enforces_capacity() {
    let mut a = ContextTable::with_capacity(DIM, 3).unwrap();
    fill(&mut a, &["a0", "a1"]);
    let mut b = ContextTable::with_capacity(DIM, 3).unwrap();
    put(&mut b, "b0", basis(2));
    put(&mut b, "b1", basis(3));
    let results = run_ranks(vec![a, b], |_, table, ctx| table.all_gather(ctx));
    for (mut table, result) in results {
        result.unwrap();
        assert_eq!(table.len(), 3);
        assert_eq!(live_ids(&mut table), set(&["a1", "b0", "b1"]));
    }
}

#[test]
fn compaction_runs_when_tombstones_reach_live_count() {
    let mut table = ContextTable::with_capacity(DIM, 2).unwrap();
    fill(&mut table, &["a", "b", "c", "d"]);
    assert!(table.total_rows() <= 2 * table.len());
}