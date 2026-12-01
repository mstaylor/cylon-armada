"""ContextManager resolves the ContextTable LRU capacity through its config chain."""

import os
import sys

import numpy as np
import pytest

pytest.importorskip("cylon_armada.context_table")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "target", "shared", "scripts"))

from context.manager import ContextManager  # noqa: E402

DIM = 8


def make_manager(**kwargs):
    return ContextManager(
        backend="cylon",
        embedding_dim=DIM,
        persist_to_redis=False,
        snapshot_context_table=False,
        **kwargs,
    )


def test_capacity_defaults_to_unbounded(monkeypatch):
    monkeypatch.delenv("CONTEXT_TABLE_CAPACITY", raising=False)
    assert make_manager().get_context_table().capacity == 0


def test_capacity_resolves_from_environment(monkeypatch):
    monkeypatch.setenv("CONTEXT_TABLE_CAPACITY", "16")
    assert make_manager().get_context_table().capacity == 16


def test_explicit_capacity_overrides_environment(monkeypatch):
    monkeypatch.setenv("CONTEXT_TABLE_CAPACITY", "16")
    assert make_manager(context_table_capacity=4).get_context_table().capacity == 4


@pytest.mark.parametrize("raw", ["-1", "ten", "1.5"])
def test_invalid_environment_capacity_raises(monkeypatch, raw):
    monkeypatch.setenv("CONTEXT_TABLE_CAPACITY", raw)
    with pytest.raises(ValueError):
        make_manager()


def test_capacity_survives_load_from_ipc(monkeypatch):
    monkeypatch.delenv("CONTEXT_TABLE_CAPACITY", raising=False)
    source = make_manager()
    for i in range(6):
        v = np.zeros(DIM, dtype=np.float32)
        v[i] = 1.0
        source.cache_embedding(f"c{i}", v)
    manager = make_manager(context_table_capacity=3)
    manager.load_from_ipc(source.to_ipc())
    table = manager.get_context_table()
    assert table.capacity == 3
    assert table.size == 3
