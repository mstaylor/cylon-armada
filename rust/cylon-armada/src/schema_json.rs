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

//! JSON form of Arrow schemas shared by the DAG fixtures and the MCP tools:
//! an array of `{"name", "nullable", "type"}` field objects.

use std::fmt;
use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use serde_json::{json, Map, Value};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchemaJsonError {
    NotAnArray,
    MissingKey { field: String, key: &'static str },
    UnknownType(String),
    Unsupported(String),
}

impl fmt::Display for SchemaJsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SchemaJsonError::NotAnArray => write!(f, "schema must be a JSON array of field objects"),
            SchemaJsonError::MissingKey { field, key } => {
                write!(f, "field {field:?} is missing required key {key:?}")
            }
            SchemaJsonError::UnknownType(t) => write!(
                f,
                "unknown type {t}; expected bool, int32, int64, float32, float64, utf8, large_utf8 or fixed_size_list"
            ),
            SchemaJsonError::Unsupported(t) => write!(f, "type {t} has no JSON form"),
        }
    }
}

impl std::error::Error for SchemaJsonError {}

pub fn schema_from_json(v: &Value) -> Result<SchemaRef, SchemaJsonError> {
    let fields = v
        .as_array()
        .ok_or(SchemaJsonError::NotAnArray)?
        .iter()
        .map(field_from_json)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Arc::new(Schema::new(fields)))
}

pub fn schema_to_json(s: &Schema) -> Value {
    Value::Array(
        s.fields()
            .iter()
            .map(|f| field_to_json(f).expect("schema built from JSON has a JSON form"))
            .collect(),
    )
}

/// Like [`schema_to_json`], but reports types that have no JSON form instead of panicking.
pub fn try_schema_to_json(s: &Schema) -> Result<Value, SchemaJsonError> {
    s.fields()
        .iter()
        .map(|f| field_to_json(f))
        .collect::<Result<Vec<_>, _>>()
        .map(Value::Array)
}

fn field_from_json(v: &Value) -> Result<Field, SchemaJsonError> {
    let name = v
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| SchemaJsonError::MissingKey { field: v.to_string(), key: "name" })?;
    let nullable = v
        .get("nullable")
        .and_then(Value::as_bool)
        .ok_or_else(|| SchemaJsonError::MissingKey { field: name.to_string(), key: "nullable" })?;
    let ty = v
        .get("type")
        .ok_or_else(|| SchemaJsonError::MissingKey { field: name.to_string(), key: "type" })?;
    Ok(Field::new(name, type_from_json(name, ty)?, nullable))
}

fn type_from_json(field: &str, v: &Value) -> Result<DataType, SchemaJsonError> {
    if let Some(s) = v.as_str() {
        return match s {
            "bool" => Ok(DataType::Boolean),
            "int32" => Ok(DataType::Int32),
            "int64" => Ok(DataType::Int64),
            "float32" => Ok(DataType::Float32),
            "float64" => Ok(DataType::Float64),
            "utf8" => Ok(DataType::Utf8),
            "large_utf8" => Ok(DataType::LargeUtf8),
            other => Err(SchemaJsonError::UnknownType(other.to_string())),
        };
    }
    let fsl = v
        .as_object()
        .and_then(|o| if o.len() == 1 { o.get("fixed_size_list") } else { None })
        .ok_or_else(|| SchemaJsonError::UnknownType(v.to_string()))?;
    let size = fsl
        .get("size")
        .and_then(Value::as_i64)
        .filter(|s| *s > 0 && *s <= i32::MAX as i64)
        .ok_or_else(|| SchemaJsonError::MissingKey { field: field.to_string(), key: "size" })?;
    let item = fsl
        .get("item")
        .ok_or_else(|| SchemaJsonError::MissingKey { field: field.to_string(), key: "item" })?;
    Ok(DataType::FixedSizeList(Arc::new(field_from_json(item)?), size as i32))
}

fn field_to_json(f: &Field) -> Result<Value, SchemaJsonError> {
    Ok(json!({
        "name": f.name(),
        "nullable": f.is_nullable(),
        "type": type_to_json(f.data_type())?,
    }))
}

fn type_to_json(t: &DataType) -> Result<Value, SchemaJsonError> {
    Ok(match t {
        DataType::Boolean => json!("bool"),
        DataType::Int32 => json!("int32"),
        DataType::Int64 => json!("int64"),
        DataType::Float32 => json!("float32"),
        DataType::Float64 => json!("float64"),
        DataType::Utf8 => json!("utf8"),
        DataType::LargeUtf8 => json!("large_utf8"),
        DataType::FixedSizeList(item, size) => {
            let mut inner = Map::new();
            inner.insert("size".into(), json!(size));
            inner.insert("item".into(), field_to_json(item)?);
            json!({ "fixed_size_list": inner })
        }
        other => return Err(SchemaJsonError::Unsupported(other.to_string())),
    })
}