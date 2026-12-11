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

//! Agentic workflow DAG compiler, matching `cpp/src/compiler/dag_compiler.cpp`.
//!
//! An edge is ZeroCopy when every consumer input field is found exactly once by
//! name among the producer's output fields, with an equal type (nested field
//! names are ignored), and a nullable producer field never feeds a non-nullable
//! consumer field. Producer fields the consumer does not read are projected away.

use std::collections::BTreeMap;
use std::fmt;

use arrow::datatypes::SchemaRef;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollectivePattern {
    Scatter,
    ScatterGather,
    Reduce,
    PointToPoint,
    Broadcast,
    AllGather,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransferMode {
    ZeroCopy,
    Convert,
}

#[derive(Debug, Clone)]
pub struct AgentOperator {
    pub name: String,
    pub pattern: CollectivePattern,
    pub schema_in: SchemaRef,
    pub schema_out: SchemaRef,
}

#[derive(Debug, Clone, Default)]
pub struct WorkflowDag {
    pub operators: Vec<AgentOperator>,
    pub edges: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EdgePlan {
    pub producer: String,
    pub consumer: String,
    pub mode: TransferMode,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ExecutionPlan {
    pub edges: Vec<EdgePlan>,
    pub assignments: BTreeMap<String, CollectivePattern>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DagError {
    UnknownOperator { producer: String, consumer: String },
    SchemaMismatch { producer: String, consumer: String, reason: String },
}

impl fmt::Display for DagError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DagError::UnknownOperator { producer, consumer } => {
                write!(f, "edge {producer} -> {consumer} references unknown operator")
            }
            DagError::SchemaMismatch { producer, consumer, reason } => {
                write!(f, "schema_mismatch on edge {producer} -> {consumer}: {reason}")
            }
        }
    }
}

impl std::error::Error for DagError {}

/// Report every edge as ZeroCopy or Convert. Never fails.
pub fn check_edges(dag: &WorkflowDag) -> Vec<EdgePlan> {
    dag.edges
        .iter()
        .map(|(p, c)| {
            let (mode, note) = match (find(dag, p), find(dag, c)) {
                (Some(prod), Some(cons)) => match edge_compatible(prod, cons) {
                    Ok(()) => (TransferMode::ZeroCopy, String::new()),
                    Err(reason) => (TransferMode::Convert, reason),
                },
                _ => (TransferMode::Convert, "edge references unknown operator".to_string()),
            };
            EdgePlan { producer: p.clone(), consumer: c.clone(), mode, note }
        })
        .collect()
}

/// Fail on the first incompatible edge or unknown operator; otherwise every edge is ZeroCopy.
pub fn compile(dag: &WorkflowDag) -> Result<ExecutionPlan, DagError> {
    let mut edges = Vec::with_capacity(dag.edges.len());
    for (p, c) in &dag.edges {
        let (prod, cons) = match (find(dag, p), find(dag, c)) {
            (Some(prod), Some(cons)) => (prod, cons),
            _ => {
                return Err(DagError::UnknownOperator { producer: p.clone(), consumer: c.clone() })
            }
        };
        edge_compatible(prod, cons).map_err(|reason| DagError::SchemaMismatch {
            producer: p.clone(),
            consumer: c.clone(),
            reason,
        })?;
        edges.push(EdgePlan {
            producer: p.clone(),
            consumer: c.clone(),
            mode: TransferMode::ZeroCopy,
            note: String::new(),
        });
    }
    let assignments = dag.operators.iter().map(|op| (op.name.clone(), op.pattern)).collect();
    Ok(ExecutionPlan { edges, assignments })
}

fn find<'a>(dag: &'a WorkflowDag, name: &str) -> Option<&'a AgentOperator> {
    dag.operators.iter().find(|op| op.name == name)
}

fn edge_compatible(producer: &AgentOperator, consumer: &AgentOperator) -> Result<(), String> {
    let p = producer.schema_out.fields();
    for cf in consumer.schema_in.fields().iter() {
        let name = cf.name();
        let mut matches = p.iter().filter(|pf| pf.name() == name);
        let pf = matches
            .next()
            .ok_or_else(|| format!("missing consumer field: {name}"))?;
        if matches.next().is_some() {
            return Err(format!("ambiguous producer field: {name}"));
        }
        if !pf.data_type().equals_datatype(cf.data_type()) {
            return Err(format!(
                "type mismatch at field {name}: producer {} vs consumer {}",
                pf.data_type(),
                cf.data_type()
            ));
        }
        if pf.is_nullable() && !cf.is_nullable() {
            return Err(format!(
                "nullable producer field feeds non-nullable consumer field: {name}"
            ));
        }
    }
    Ok(())
}