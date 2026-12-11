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

use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Array, Int64Array};
use arrow::datatypes::SchemaRef;
use arrow::ipc::reader::StreamReader;
use arrow::ipc::writer::StreamWriter;
use arrow::record_batch::RecordBatch;
use cylon::error::{Code, CylonError, CylonResult};
use cylon::net::comm_operations::ReduceOp as CylonReduceOp;
use cylon::net::fmi::{ChannelType, FMICommunicator, FMIConfig};
use cylon::table::{Column, Table};
use cylon::CylonContext;
use cylon_armada::context::ContextTable;

use crate::config::{ConfigError, Connection};
use crate::ipc;
use crate::job::{Channel, Job, Op, ReduceOp};

/// The result of one op on one rank, with the bytes it contributed and received.
pub struct Outcome {
    pub result: Option<RecordBatch>,
    pub bytes_in: u64,
    pub bytes_out: u64,
}

/// Run `op` on one rank with no communicator. Data ops return their input unchanged.
pub fn run_local(op: Op, input: Option<&Path>) -> Result<Option<RecordBatch>, String> {
    if op == Op::Barrier {
        return Ok(None);
    }
    let path = input.ok_or_else(|| format!("{} requires input", op.as_str()))?;
    let batch = ipc::read_batch(path)?;
    match op {
        Op::ContextBroadcast | Op::ContextAllgather => {
            let mut table = context_table(batch, path)?;
            Ok(Some(table.batch().clone()))
        }
        _ => Ok(Some(batch)),
    }
}

/// Build a distributed context whose communicator joins `job.comm_name` through Redis.
pub fn build_context(job: &Job, conn: &Connection) -> CylonResult<Arc<CylonContext>> {
    let (channel_type, host, port, resolve_ip) = match job.channel {
        Channel::DirectRedis => {
            let port = conn.listen_port.ok_or_else(|| {
                CylonError::new(Code::Invalid, ConfigError::Missing("ARMADA_LISTEN_PORT").to_string())
            })?;
            (ChannelType::DirectRedis, conn.advertise_host.clone().unwrap_or_default(), port, false)
        }
        Channel::Direct => {
            let (host, port) = conn.rendezvous.clone().ok_or_else(|| {
                CylonError::new(Code::Invalid, ConfigError::Missing("TCPUNCH_HOST").to_string())
            })?;
            let resolve_ip = host.parse::<std::net::IpAddr>().is_err();
            (ChannelType::Direct, host, port, resolve_ip)
        }
        other => {
            return Err(CylonError::new(
                Code::Invalid,
                ConfigError::ChannelNotBuilt(other).to_string(),
            ))
        }
    };
    let mut builder = FMIConfig::builder()
        .rank(job.rank.unwrap_or(0) as i32)
        .world_size(job.world_size as i32)
        .host(&host)
        .port(port)
        .resolve_ip(resolve_ip)
        .max_timeout(conn.max_timeout_ms)
        .comm_name(&job.comm_name)
        .nonblocking(conn.nonblocking)
        .enable_ping(conn.enable_ping)
        .redis_host(&conn.redis_host)
        .redis_port(conn.redis_port)
        .redis_namespace(&conn.redis_namespace)
        .channel_type(channel_type)?;
    if let Some(advertise) = &conn.advertise_host {
        builder = builder.advertise_host(advertise);
    }
    let comm = FMICommunicator::make(&builder.build())?;
    let mut ctx = CylonContext::new(true);
    ctx.set_communicator(comm);
    Ok(Arc::new(ctx))
}

/// Run `job.op` on this rank through the communicator in `ctx`.
pub fn run_distributed(job: &Job, ctx: &Arc<CylonContext>, input: Option<&Path>) -> Result<Outcome, String> {
    let comm = ctx
        .get_communicator()
        .ok_or_else(|| "distributed op requires a communicator".to_string())?;
    let rank = comm.get_rank();
    let world_size = comm.get_world_size() as usize;
    let op = job.op.as_str();
    let cylon = |e: CylonError| format!("{op} failed on rank {rank}: {e}");
    if job.op == Op::Barrier {
        comm.barrier().map_err(cylon)?;
        return Ok(Outcome { result: None, bytes_in: 0, bytes_out: 0 });
    }
    let path = input.ok_or_else(|| format!("{op} requires input"))?;
    let root = job.root.map(|r| r as i32);
    match job.op {
        Op::Broadcast => {
            let root = root.ok_or("broadcast requires root")?;
            let mut shared = if rank == root {
                Some(Table::from_record_batch(ctx.clone(), ipc::read_batch(path)?).map_err(cylon)?)
            } else {
                None
            };
            let sent = shared.as_ref().map(table_bytes).unwrap_or(0);
            comm.bcast(&mut shared, root, ctx.clone()).map_err(cylon)?;
            let table = shared.ok_or_else(|| format!("broadcast left rank {rank} without a table"))?;
            let schema = table
                .batches()
                .first()
                .map(|b| b.schema())
                .ok_or_else(|| format!("broadcast delivered no batches to rank {rank}"))?;
            let result = concat(&schema, std::slice::from_ref(&table))?;
            let received = if rank == root { 0 } else { batch_bytes(&result) };
            Ok(Outcome { result: Some(result), bytes_in: received, bytes_out: sent })
        }
        Op::Gather => {
            let root = root.ok_or("gather requires root")?;
            let batch = ipc::read_batch(path)?;
            let schema = batch.schema();
            let mine = Table::from_record_batch(ctx.clone(), batch).map_err(cylon)?;
            let tables = comm.gather(&mine, root, true, ctx.clone()).map_err(cylon)?;
            let result = if rank == root {
                concat(&schema, &tables)?
            } else {
                RecordBatch::new_empty(schema)
            };
            Ok(Outcome { bytes_in: from_others(&tables, rank), bytes_out: table_bytes(&mine), result: Some(result) })
        }
        Op::Allgather => {
            let batch = ipc::read_batch(path)?;
            let schema = batch.schema();
            let mine = Table::from_record_batch(ctx.clone(), batch).map_err(cylon)?;
            let tables = comm.all_gather(&mine, ctx.clone()).map_err(cylon)?;
            let result = concat(&schema, &tables)?;
            Ok(Outcome {
                bytes_in: from_others(&tables, rank),
                bytes_out: table_bytes(&mine),
                result: Some(result),
            })
        }
        Op::Allreduce => {
            let reduce_op = job.reduce_op.ok_or("allreduce requires reduce_op")?;
            let batch = ipc::read_batch(path)?;
            let mut columns = Vec::with_capacity(batch.num_columns());
            for (field, array) in batch.schema().fields().iter().zip(batch.columns()) {
                if !field.data_type().is_numeric() {
                    return Err(format!(
                        "allreduce requires numeric columns; column {} is {}",
                        field.name(),
                        field.data_type()
                    ));
                }
                let reduced = comm
                    .all_reduce_column(&Column::new(array.clone()), cylon_reduce_op(reduce_op))
                    .map_err(cylon)?;
                columns.push(reduced.data().clone());
            }
            let result = RecordBatch::try_new(batch.schema(), columns)
                .map_err(|e| format!("allreduce result on rank {rank} does not fit the input schema: {e}"))?;
            Ok(Outcome { bytes_in: batch_bytes(&result), bytes_out: batch_bytes(&batch), result: Some(result) })
        }
        Op::AllToAll => {
            let batch = ipc::read_batch(path)?;
            let schema = batch.schema();
            let slices = contiguous_slices(&batch, world_size)
                .iter()
                .map(to_stream_bytes)
                .collect::<Result<Vec<_>, _>>()?;
            let sent = slices.iter().enumerate().filter(|(j, _)| *j as i32 != rank).map(|(_, s)| s.len() as u64).sum();
            let received = comm.all_to_all(slices).map_err(cylon)?;
            let bytes_in = received.iter().enumerate().filter(|(j, _)| *j as i32 != rank).map(|(_, s)| s.len() as u64).sum();
            let parts = received.iter().map(|b| from_stream_bytes(b)).collect::<Result<Vec<_>, _>>()?;
            let result = arrow::compute::concat_batches(&schema, &parts)
                .map_err(|e| format!("all_to_all on rank {rank} received incompatible slices: {e}"))?;
            Ok(Outcome { result: Some(result), bytes_in, bytes_out: sent })
        }
        Op::ContextBroadcast | Op::ContextAllgather => {
            let batch = ipc::read_batch(path)?;
            let contributed = batch_bytes(&batch);
            let mut table = context_table(batch, path)?;
            if job.op == Op::ContextBroadcast {
                let root = root.ok_or("context_broadcast requires root")?;
                table.broadcast(ctx, root).map_err(cylon)?;
            } else {
                table.all_gather(ctx).map_err(cylon)?;
            }
            let result = table.batch().clone();
            let sent = if job.op == Op::ContextBroadcast && root != Some(rank) { 0 } else { contributed };
            Ok(Outcome { bytes_in: batch_bytes(&result), bytes_out: sent, result: Some(result) })
        }
        Op::Scatter => {
            let root = root.ok_or("scatter requires root")?;
            let tables = if rank == root {
                contiguous_slices(&ipc::read_batch(path)?, world_size)
                    .into_iter()
                    .map(|b| Table::from_record_batch(ctx.clone(), b))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(cylon)?
            } else {
                Vec::new()
            };
            let sent = tables
                .iter()
                .enumerate()
                .filter(|(target, _)| *target as i32 != rank)
                .map(|(_, table)| table.batches().iter().map(slice_bytes).sum::<u64>())
                .sum();
            let shard = comm.scatter(&tables, root, ctx.clone()).map_err(cylon)?;
            let schema = shard.schema().ok_or_else(|| format!("scatter delivered no schema to rank {rank}"))?;
            let result = concat(&schema, std::slice::from_ref(&shard))?;
            let received = if rank == root { 0 } else { slice_bytes(&result) };
            Ok(Outcome { result: Some(result), bytes_in: received, bytes_out: sent })
        }
        Op::Reduce => {
            let root = root.ok_or("reduce requires root")?;
            let reduce_op = job.reduce_op.ok_or("reduce requires reduce_op")?;
            let batch = ipc::read_batch(path)?;
            if let Some(field) = batch.schema().fields().iter().find(|f| !f.data_type().is_numeric()) {
                return Err(format!("reduce requires numeric columns; column {} is {}", field.name(), field.data_type()));
            }
            let rows = batch.num_rows() as i64;
            let nulls: i64 = batch.columns().iter().map(|c| c.null_count() as i64).sum();
            let shape = Column::new(Arc::new(Int64Array::from(vec![rows, -rows, nulls])));
            let agreed = comm.all_reduce_column(&shape, CylonReduceOp::Max).map_err(cylon)?;
            let agreed = agreed
                .data()
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| format!("reduce shape check on rank {rank} returned a non-int64 column"))?;
            if agreed.value(0) != -agreed.value(1) {
                return Err(format!(
                    "reduce requires equal row counts on every rank; counts range from {} to {}",
                    -agreed.value(1),
                    agreed.value(0)
                ));
            }
            if agreed.value(2) > 0 {
                return Err("reduce does not accept nulls; at least one rank's input has nulls".to_string());
            }
            let mut columns = Vec::with_capacity(batch.num_columns());
            for array in batch.columns() {
                let reduced = comm
                    .reduce_column(&Column::new(array.clone()), cylon_reduce_op(reduce_op), root)
                    .map_err(cylon)?;
                columns.push(reduced.data().clone());
            }
            let result = if rank == root {
                RecordBatch::try_new(batch.schema(), columns)
                    .map_err(|e| format!("reduce result on rank {rank} does not fit the input schema: {e}"))?
            } else {
                RecordBatch::new_empty(batch.schema())
            };
            let sent = if rank == root { 0 } else { batch_bytes(&batch) };
            let received = if rank == root { batch_bytes(&result) } else { 0 };
            Ok(Outcome { result: Some(result), bytes_in: received, bytes_out: sent })
        }
        Op::Barrier => unreachable!("handled above"),
    }
}

fn context_table(batch: RecordBatch, path: &Path) -> Result<ContextTable, String> {
    ContextTable::from_record_batch(batch)
        .map_err(|e| format!("input {} is not a ContextTable: {e}", path.display()))
}

fn cylon_reduce_op(op: ReduceOp) -> CylonReduceOp {
    match op {
        ReduceOp::Sum => CylonReduceOp::Sum,
        ReduceOp::Min => CylonReduceOp::Min,
        ReduceOp::Max => CylonReduceOp::Max,
        ReduceOp::Prod => CylonReduceOp::Prod,
    }
}

fn concat(schema: &SchemaRef, tables: &[Table]) -> Result<RecordBatch, String> {
    let batches: Vec<&RecordBatch> = tables.iter().flat_map(|t| t.batches().iter()).collect();
    arrow::compute::concat_batches(schema, batches)
        .map_err(|e| format!("cannot combine received tables: {e}"))
}

fn batch_bytes(batch: &RecordBatch) -> u64 {
    batch.get_array_memory_size() as u64
}

fn slice_bytes(batch: &RecordBatch) -> u64 {
    batch
        .columns()
        .iter()
        .map(|c| c.to_data().get_slice_memory_size().unwrap_or_else(|_| c.get_array_memory_size()) as u64)
        .sum()
}

fn table_bytes(table: &Table) -> u64 {
    table.batches().iter().map(batch_bytes).sum()
}

fn from_others(tables: &[Table], rank: i32) -> u64 {
    tables
        .iter()
        .enumerate()
        .filter(|(source, _)| *source as i32 != rank)
        .map(|(_, table)| table_bytes(table))
        .sum()
}

fn contiguous_slices(batch: &RecordBatch, parts: usize) -> Vec<RecordBatch> {
    let rows = batch.num_rows();
    let (base, extra) = (rows / parts, rows % parts);
    let mut offset = 0;
    (0..parts)
        .map(|j| {
            let len = base + usize::from(j < extra);
            let slice = batch.slice(offset, len);
            offset += len;
            slice
        })
        .collect()
}

fn to_stream_bytes(batch: &RecordBatch) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let mut writer = StreamWriter::try_new(&mut buf, &batch.schema())
        .map_err(|e| format!("cannot encode all_to_all slice: {e}"))?;
    writer.write(batch).map_err(|e| format!("cannot encode all_to_all slice: {e}"))?;
    writer.finish().map_err(|e| format!("cannot encode all_to_all slice: {e}"))?;
    drop(writer);
    Ok(buf)
}

fn from_stream_bytes(bytes: &[u8]) -> Result<RecordBatch, String> {
    let reader = StreamReader::try_new(Cursor::new(bytes), None)
        .map_err(|e| format!("cannot decode all_to_all slice: {e}"))?;
    let schema = reader.schema();
    let batches = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("cannot decode all_to_all slice: {e}"))?;
    arrow::compute::concat_batches(&schema, &batches)
        .map_err(|e| format!("cannot decode all_to_all slice: {e}"))
}
