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

//! MCP server for Cylon-armada: DAG compilation, named ContextTables, local
//! collectives through `armada-rank`, and experiment sweeps behind a confirmation gate.

pub mod config;
pub mod launch;
pub mod paths;
pub mod payload;
pub mod plans;
pub mod resources;
pub mod runs;
pub mod server;
pub mod store;
pub mod tools;
