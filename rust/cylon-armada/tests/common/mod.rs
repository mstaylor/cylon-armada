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
#![allow(dead_code)]

use std::any::Any;
use std::sync::{Arc, Barrier, Mutex};

use cylon::error::CylonResult;
use cylon::net::comm_operations::ReduceOp;
use cylon::net::communicator::Communicator;
use cylon::net::serialize::{deserialize_table, serialize_table};
use cylon::net::{Channel, CommType};
use cylon::{CylonContext, CylonError, Table};
use cylon_armada::context::ContextTable;

pub struct InProcessGroup {
    world_size: usize,
    barrier: Barrier,
    slots: Mutex<Vec<Option<Vec<u8>>>>,
}

impl InProcessGroup {
    fn new(world_size: usize) -> Arc<Self> {
        Arc::new(Self {
            world_size,
            barrier: Barrier::new(world_size),
            slots: Mutex::new(vec![None; world_size]),
        })
    }
}

pub struct InProcessCommunicator {
    rank: usize,
    group: Arc<InProcessGroup>,
}

fn unsupported<T>() -> CylonResult<T> {
    Err(CylonError::NotImplemented("not used by ContextTable tests".into()))
}

impl Communicator for InProcessCommunicator {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn get_rank(&self) -> i32 {
        self.rank as i32
    }
    fn get_world_size(&self) -> i32 {
        self.group.world_size as i32
    }
    fn get_comm_type(&self) -> CommType {
        CommType::Local
    }
    fn is_finalized(&self) -> bool {
        false
    }
    fn create_channel(&self) -> CylonResult<Box<dyn Channel>> {
        unsupported()
    }
    fn finalize(&mut self) -> CylonResult<()> {
        Ok(())
    }
    fn barrier(&self) -> CylonResult<()> {
        self.group.barrier.wait();
        Ok(())
    }
    fn send(&self, _data: &[u8], _dest: i32, _tag: i32) -> CylonResult<()> {
        unsupported()
    }
    fn recv(&self, _buffer: &mut Vec<u8>, _source: i32, _tag: i32) -> CylonResult<()> {
        unsupported()
    }
    fn all_to_all(&self, _send_data: Vec<Vec<u8>>) -> CylonResult<Vec<Vec<u8>>> {
        unsupported()
    }
    fn allgather(&self, _data: &[u8]) -> CylonResult<Vec<Vec<u8>>> {
        unsupported()
    }
    fn broadcast(&self, _data: &mut Vec<u8>, _root: i32) -> CylonResult<()> {
        unsupported()
    }

    fn bcast(&self, table: &mut Option<Table>, bcast_root: i32, ctx: Arc<CylonContext>) -> CylonResult<()> {
        let root = bcast_root as usize;
        if self.rank == root {
            let bytes = serialize_table(table.as_ref().expect("root must provide a table"))?;
            self.group.slots.lock().unwrap()[root] = Some(bytes);
        }
        self.group.barrier.wait();
        if self.rank != root {
            let received = self.group.slots.lock().unwrap().get(root).cloned().flatten();
            if let Some(bytes) = received {
                *table = Some(deserialize_table(ctx, &bytes)?);
            }
        }
        self.group.barrier.wait();
        Ok(())
    }

    fn gather(&self, _table: &Table, _root: i32, _from_root: bool, _ctx: Arc<CylonContext>) -> CylonResult<Vec<Table>> {
        unsupported()
    }

    fn all_gather(&self, table: &Table, ctx: Arc<CylonContext>) -> CylonResult<Vec<Table>> {
        let bytes = serialize_table(table)?;
        self.group.slots.lock().unwrap()[self.rank] = Some(bytes);
        self.group.barrier.wait();
        let all: Vec<Vec<u8>> = self
            .group
            .slots
            .lock()
            .unwrap()
            .iter()
            .map(|s| s.clone().expect("every rank contributes"))
            .collect();
        self.group.barrier.wait();
        all.iter().map(|b| deserialize_table(ctx.clone(), b)).collect()
    }

    fn all_reduce_column(&self, _values: &cylon::table::Column, _op: ReduceOp) -> CylonResult<cylon::table::Column> {
        unsupported()
    }
    fn allgather_column(&self, _values: &cylon::table::Column) -> CylonResult<Vec<cylon::table::Column>> {
        unsupported()
    }
    fn all_reduce_scalar(&self, _value: &cylon::scalar::Scalar, _op: ReduceOp) -> CylonResult<cylon::scalar::Scalar> {
        unsupported()
    }
    fn allgather_scalar(&self, _value: &cylon::scalar::Scalar) -> CylonResult<cylon::table::Column> {
        unsupported()
    }
}

pub fn distributed_contexts(world_size: usize) -> Vec<Arc<CylonContext>> {
    let group = InProcessGroup::new(world_size);
    (0..world_size)
        .map(|rank| {
            let mut ctx = CylonContext::new(true);
            ctx.set_communicator(Arc::new(InProcessCommunicator {
                rank,
                group: group.clone(),
            }));
            Arc::new(ctx)
        })
        .collect()
}

pub fn run_ranks<F>(tables: Vec<ContextTable>, op: F) -> Vec<(ContextTable, CylonResult<()>)>
where
    F: Fn(usize, &mut ContextTable, &Arc<CylonContext>) -> CylonResult<()> + Sync,
{
    let contexts = distributed_contexts(tables.len());
    std::thread::scope(|s| {
        let handles: Vec<_> = tables
            .into_iter()
            .zip(contexts.iter())
            .enumerate()
            .map(|(rank, (mut table, ctx))| {
                let op = &op;
                s.spawn(move || {
                    let result = op(rank, &mut table, ctx);
                    (table, result)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    })
}
