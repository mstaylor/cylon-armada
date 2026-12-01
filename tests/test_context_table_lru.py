"""LRU capacity tests for the compiled Cylon ContextTable binding."""

import numpy as np
import pytest

context_table = pytest.importorskip("cylon_armada.context_table")
ContextTable = context_table.ContextTable

DIM = 8


def basis(i):
    v = np.zeros(DIM, dtype=np.float32)
    v[i % DIM] = 1.0
    return v


def random_unit(rng):
    v = rng.standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def live_ids(table):
    batch = table.to_arrow()
    ids = batch.column("context_id").to_pylist()
    return {cid for cid in ids if table.get(cid) is not None}


def fill(table, names):
    for i, name in enumerate(names):
        table.put(name, embedding=basis(i))


def test_default_table_is_unbounded():
    table = ContextTable(DIM)
    rng = np.random.default_rng(0)
    for i in range(50):
        table.put(f"c{i}", embedding=random_unit(rng))
    assert table.capacity == 0
    assert table.size == 50
    assert table.evictions == 0


def test_insert_past_capacity_evicts_least_recently_used():
    table = ContextTable(DIM, capacity=3)
    fill(table, ["a", "b", "c", "d"])
    assert table.size == 3
    assert table.evictions == 1
    assert table.get("a") is None
    assert all(table.get(k) is not None for k in ["b", "c", "d"])


def test_get_refreshes_recency():
    table = ContextTable(DIM, capacity=3)
    fill(table, ["a", "b", "c"])
    table.get("a")
    table.put("d", embedding=basis(3))
    assert table.get("b") is None
    assert table.get("a") is not None


def test_search_hit_refreshes_recency_of_top_result():
    table = ContextTable(DIM, capacity=3)
    fill(table, ["a", "b", "c"])
    hits = table.search(basis(0), threshold=0.9, top_k=1)
    assert len(hits) == 1
    table.put("d", embedding=basis(3))
    assert table.get("a") is not None
    assert table.get("b") is None


def test_search_miss_does_not_refresh_recency():
    table = ContextTable(DIM, capacity=3)
    fill(table, ["a", "b", "c"])
    assert table.search(basis(5), threshold=0.9, top_k=1) == []
    table.put("d", embedding=basis(3))
    assert table.get("a") is None


def test_updating_existing_key_refreshes_without_evicting():
    table = ContextTable(DIM, capacity=3)
    fill(table, ["a", "b", "c"])
    table.put("a", embedding=basis(0))
    assert table.size == 3
    assert table.evictions == 0
    table.put("d", embedding=basis(3))
    assert table.get("b") is None
    assert table.get("a") is not None


def test_remove_frees_a_slot():
    table = ContextTable(DIM, capacity=2)
    fill(table, ["a", "b"])
    table.remove("a")
    table.put("c", embedding=basis(2))
    assert table.evictions == 0
    assert table.size == 2


def test_capacity_one_keeps_only_latest():
    table = ContextTable(DIM, capacity=1)
    fill(table, ["a", "b", "c"])
    assert table.size == 1
    assert table.evictions == 2
    assert live_ids(table) == {"c"}


def test_stored_rows_stay_bounded_under_churn():
    capacity = 4
    table = ContextTable(DIM, capacity=capacity)
    rng = np.random.default_rng(1)
    for i in range(100):
        table.put(f"c{i}", embedding=random_unit(rng))
    assert table.size == capacity
    assert table.evictions == 100 - capacity
    assert table.total_rows <= 2 * capacity
    assert live_ids(table) == {f"c{i}" for i in range(96, 100)}


def test_search_never_returns_evicted_entries():
    table = ContextTable(DIM, capacity=2)
    fill(table, ["a", "b", "c"])
    hits = table.search(basis(0), threshold=0.5, top_k=5)
    ids = table.to_arrow().column("context_id")
    assert [ids[h["index"]].as_py() for h in hits] == []


def test_search_results_map_to_live_rows_after_compaction():
    table = ContextTable(DIM, capacity=3)
    fill(table, ["a", "b", "c", "d", "e", "f", "g"])
    hits = table.search(basis(6), threshold=0.9, top_k=1)
    ids = table.to_arrow().column("context_id")
    assert [ids[h["index"]].as_py() for h in hits] == ["g"]


def test_setting_capacity_on_loaded_table_keeps_most_recent_rows():
    source = ContextTable(DIM)
    fill(source, [f"c{i}" for i in range(6)])
    table = ContextTable.from_ipc(source.to_ipc())
    table.capacity = 2
    assert table.size == 2
    assert table.evictions == 4
    assert live_ids(table) == {"c4", "c5"}


def test_shrinking_capacity_evicts_down_to_new_bound():
    table = ContextTable(DIM, capacity=5)
    fill(table, ["a", "b", "c", "d", "e"])
    table.get("a")
    table.capacity = 2
    assert live_ids(table) == {"e", "a"}


def test_ipc_round_trip_contains_only_live_rows():
    table = ContextTable(DIM, capacity=2)
    fill(table, ["a", "b", "c"])
    restored = ContextTable.from_ipc(table.to_ipc())
    assert restored.size == 2
    assert set(restored.to_arrow().column("context_id").to_pylist()) == {"b", "c"}


def test_negative_capacity_is_rejected():
    with pytest.raises(ValueError):
        ContextTable(DIM, capacity=-1)
    table = ContextTable(DIM)
    with pytest.raises(ValueError):
        table.capacity = -5
