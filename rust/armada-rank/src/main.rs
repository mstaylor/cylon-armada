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

mod config;
mod ipc;
use armada_rank::job;
mod ops;
mod report;

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::Parser;
use serde_json::{Map, Value};

use job::Job;
use report::{RankError, Timing};

#[derive(Parser)]
#[command(about = "Run one collective or ContextTable operation as one Cylon rank")]
struct Cli {
    #[arg(long)]
    job: PathBuf,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let env = |k: &str| std::env::var(k).ok();
    let raw = match job::load_raw(&cli.job, &env) {
        Ok(raw) => raw,
        Err(error) => return fail(RankError { error, ..Default::default() }),
    };
    let job = match job::from_raw(raw.clone()) {
        Ok(job) => job,
        Err(error) => return fail(error_from_raw(&raw, error)),
    };
    let mut rank = job.rank;
    match run(&job, &mut rank) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => fail(RankError {
            rank,
            world_size: Some(job.world_size),
            comm_name: Some(job.comm_name.clone()),
            op: Some(job.op.as_str().to_string()),
            error,
        }),
    }
}

fn run(job: &Job, assigned_rank: &mut Option<u32>) -> Result<(), String> {
    job.validate()?;
    let setup = Instant::now();
    let ctx = if job.world_size > 1 {
        let conn = config::connection_from_env(job.channel).map_err(|e| e.to_string())?;
        let ctx = ops::build_context(job, &conn)
            .map_err(|e| format!("cannot join {} over the {}: {e}", job.comm_name, job.channel))?;
        *assigned_rank = Some(ctx.get_rank() as u32);
        Some(ctx)
    } else {
        *assigned_rank = Some(job.rank.unwrap_or(0));
        None
    };
    let setup_ms = setup.elapsed().as_secs_f64() * 1000.0;
    let rank = assigned_rank.unwrap_or(0);
    let input = job.input.as_deref().map(|p| job::for_rank(p, rank));
    let started = Instant::now();
    let outcome = match &ctx {
        Some(ctx) => ops::run_distributed(job, ctx, input.as_deref())?,
        None => ops::Outcome { result: ops::run_local(job.op, input.as_deref())?, bytes_in: 0, bytes_out: 0 },
    };
    let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
    if let Some(batch) = &outcome.result {
        ipc::write_batch(&job::for_rank(&job.output, rank), batch)?;
    }
    report::write_timing(
        &job::for_rank(&job.timing_output, rank),
        &Timing {
            rank,
            world_size: job.world_size,
            comm_name: &job.comm_name,
            op: job.op.as_str(),
            channel: &job.channel.to_string(),
            distributed: ctx.is_some(),
            wall_ms,
            setup_ms,
            bytes_in: outcome.bytes_in,
            bytes_out: outcome.bytes_out,
        },
    )
}

fn error_from_raw(raw: &Map<String, Value>, error: String) -> RankError {
    let number = |k: &str| raw.get(k).and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok());
    let text = |k: &str| raw.get(k).and_then(Value::as_str).map(str::to_string);
    RankError {
        rank: number("rank"),
        world_size: number("world_size"),
        comm_name: text("comm_name"),
        op: text("op"),
        error,
    }
}

fn fail(error: RankError) -> ExitCode {
    eprintln!(
        "{}",
        serde_json::to_string(&error).unwrap_or_else(|_| format!("{{\"error\":{:?}}}", error.error))
    );
    ExitCode::from(1)
}
