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
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, Float64Array, Int32Array, Int64Array,
    LargeStringArray, StringArray,
};
use arrow::datatypes::{DataType, FieldRef, SchemaRef};
use arrow::ipc::writer::FileWriter;
use arrow::record_batch::RecordBatch;
use cylon_armada::schema_json::schema_from_json;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::paths::confine;
use crate::server::ToolError;

/// Rank inputs: one existing IPC file per rank, or seeded generated columns.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum PayloadArg {
    /// Paths under the results root, one per rank of the largest world size; world size N uses the first N.
    Files(Vec<PathBuf>),
    Generate(GenerateArg),
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GenerateArg {
    /// Rows per rank.
    pub rows: u64,
    pub columns: Vec<ColumnArg>,
    /// Rank k uses seed + k.
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ColumnArg {
    pub name: String,
    /// bool, int32, int64, float32, float64, utf8, large_utf8, or {"fixed_size_list": {"size", "item"}} of float32/float64.
    #[serde(rename = "type")]
    pub data_type: Value,
}

pub enum Payload {
    Files(Vec<PathBuf>),
    Generate { schema: SchemaRef, rows: usize, seed: u64 },
}

impl Payload {
    /// Validate before anything is written: confined paths, file count, supported types.
    pub fn prepare(arg: &PayloadArg, results_root: &Path, max_world_size: u32) -> Result<Self, ToolError> {
        match arg {
            PayloadArg::Files(files) => {
                if files.len() != max_world_size as usize {
                    return Err(ToolError::Invalid(format!(
                        "payload files lists {} paths but the largest world size is {max_world_size}; give one file per rank",
                        files.len()
                    )));
                }
                let files = files.iter().map(|f| confine(results_root, f)).collect::<Result<Vec<_>, _>>()?;
                if let Some(missing) = files.iter().find(|f| !f.is_file()) {
                    return Err(ToolError::Invalid(format!("payload file {} does not exist", missing.display())));
                }
                Ok(Payload::Files(files))
            }
            PayloadArg::Generate(g) => {
                let fields: Vec<Value> = g
                    .columns
                    .iter()
                    .map(|c| json!({"name": c.name, "nullable": false, "type": c.data_type}))
                    .collect();
                let schema = schema_from_json(&Value::Array(fields))
                    .map_err(|e| ToolError::Invalid(format!("payload generate columns: {e}")))?;
                if schema.fields().is_empty() {
                    return Err(ToolError::Invalid("payload generate needs at least one column".into()));
                }
                for field in schema.fields() {
                    if !generatable(field.data_type()) {
                        return Err(ToolError::Invalid(format!(
                            "payload generate cannot fill column {} of type {}",
                            field.name(),
                            field.data_type()
                        )));
                    }
                }
                let rows = usize::try_from(g.rows)
                    .map_err(|_| ToolError::Invalid(format!("payload generate rows {} is too large", g.rows)))?;
                Ok(Payload::Generate { schema, rows, seed: g.seed })
            }
        }
    }

    /// Write `rank<k>.arrow` for every rank of `world_size` into `input_dir`.
    pub fn materialize(&self, world_size: u32, input_dir: &Path) -> Result<(), ToolError> {
        std::fs::create_dir_all(input_dir).map_err(|e| io(input_dir, e))?;
        for k in 0..world_size {
            let target = input_dir.join(format!("rank{k}.arrow"));
            match self {
                Payload::Files(files) => {
                    std::fs::copy(&files[k as usize], &target).map_err(|e| io(&target, e))?;
                }
                Payload::Generate { schema, rows, seed } => {
                    let batch = generate(schema, *rows, seed.wrapping_add(u64::from(k)))?;
                    write_ipc(&target, &batch)?;
                }
            }
        }
        Ok(())
    }
}

fn generatable(t: &DataType) -> bool {
    match t {
        DataType::FixedSizeList(item, _) => matches!(item.data_type(), DataType::Float32 | DataType::Float64),
        DataType::Boolean
        | DataType::Int32
        | DataType::Int64
        | DataType::Float32
        | DataType::Float64
        | DataType::Utf8
        | DataType::LargeUtf8 => true,
        _ => false,
    }
}

/// Deterministic for a given schema, row count and seed.
pub fn generate(schema: &SchemaRef, rows: usize, seed: u64) -> Result<RecordBatch, ToolError> {
    let mut rng = StdRng::seed_from_u64(seed);
    let columns = schema
        .fields()
        .iter()
        .map(|f| column(f.data_type(), rows, &mut rng))
        .collect::<Result<Vec<_>, _>>()?;
    RecordBatch::try_new(schema.clone(), columns).map_err(|e| ToolError::Invalid(format!("payload generate: {e}")))
}

fn column(t: &DataType, rows: usize, rng: &mut StdRng) -> Result<ArrayRef, ToolError> {
    Ok(match t {
        DataType::Boolean => Arc::new(BooleanArray::from((0..rows).map(|_| rng.gen::<bool>()).collect::<Vec<_>>())),
        DataType::Int32 => Arc::new(Int32Array::from((0..rows).map(|_| rng.gen::<i32>()).collect::<Vec<_>>())),
        DataType::Int64 => Arc::new(Int64Array::from((0..rows).map(|_| rng.gen::<i64>()).collect::<Vec<_>>())),
        DataType::Float32 => Arc::new(Float32Array::from((0..rows).map(|_| rng.gen::<f32>()).collect::<Vec<_>>())),
        DataType::Float64 => Arc::new(Float64Array::from((0..rows).map(|_| rng.gen::<f64>()).collect::<Vec<_>>())),
        DataType::Utf8 => Arc::new(StringArray::from((0..rows).map(|_| text(rng)).collect::<Vec<_>>())),
        DataType::LargeUtf8 => Arc::new(LargeStringArray::from((0..rows).map(|_| text(rng)).collect::<Vec<_>>())),
        DataType::FixedSizeList(item, size) => list(item, *size, rows, rng)?,
        other => return Err(ToolError::Invalid(format!("payload generate cannot fill type {other}"))),
    })
}

fn text(rng: &mut StdRng) -> String {
    format!("{:016x}", rng.gen::<u64>())
}

fn list(item: &FieldRef, size: i32, rows: usize, rng: &mut StdRng) -> Result<ArrayRef, ToolError> {
    let values = column(item.data_type(), rows * size as usize, rng)?;
    FixedSizeListArray::try_new(item.clone(), size, values, None)
        .map(|a| Arc::new(a) as ArrayRef)
        .map_err(|e| ToolError::Invalid(format!("payload generate: {e}")))
}

pub fn write_ipc(path: &Path, batch: &RecordBatch) -> Result<(), ToolError> {
    let file = File::create(path).map_err(|e| io(path, e))?;
    let mut writer = FileWriter::try_new(file, &batch.schema()).map_err(|e| io(path, e))?;
    writer.write(batch).map_err(|e| io(path, e))?;
    writer.finish().map_err(|e| io(path, e))
}

fn io(path: &Path, e: impl std::fmt::Display) -> ToolError {
    ToolError::Io(format!("{}: {e}", path.display()))
}
