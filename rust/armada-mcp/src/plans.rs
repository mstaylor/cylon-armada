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

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::launch::workflow::CommandSpec;
use crate::server::ToolError;

#[derive(Debug, Clone)]
pub struct Plan {
    pub plan_id: String,
    pub driver: &'static str,
    pub platform: &'static str,
    pub experiment: String,
    pub command: CommandSpec,
    pub created_at: Instant,
    pub used: bool,
}

/// Plans made in this server session. Each can run once, within the TTL.
#[derive(Default)]
pub struct PlanStore {
    plans: Mutex<HashMap<String, Plan>>,
}

impl PlanStore {
    pub fn insert(&self, driver: &'static str, platform: &'static str, experiment: String, command: CommandSpec) -> String {
        let plan_id = uuid::Uuid::new_v4().simple().to_string();
        let plan = Plan { plan_id: plan_id.clone(), driver, platform, experiment, command, created_at: Instant::now(), used: false };
        self.plans.lock().unwrap_or_else(|e| e.into_inner()).insert(plan_id.clone(), plan);
        plan_id
    }

    /// Check a plan is usable without consuming it.
    pub fn peek(&self, plan_id: &str, now: Instant, ttl: Duration) -> Result<Plan, ToolError> {
        let plans = self.plans.lock().unwrap_or_else(|e| e.into_inner());
        let plan = plans
            .get(plan_id)
            .ok_or_else(|| ToolError::Invalid(format!("no plan {plan_id:?} in this server session; call plan_sweep first")))?;
        if plan.used {
            return Err(ToolError::Invalid(format!("plan {plan_id} was already used; call plan_sweep again")));
        }
        if now.saturating_duration_since(plan.created_at) > ttl {
            return Err(ToolError::Invalid(format!(
                "plan {plan_id} expired after ARMADA_PLAN_TTL_S={}; call plan_sweep again",
                ttl.as_secs()
            )));
        }
        Ok(plan.clone())
    }

    /// Mark the plan used and return its command; fails for unknown, expired or used plans.
    pub fn take(&self, plan_id: &str, now: Instant, ttl: Duration) -> Result<Plan, ToolError> {
        let plan = self.peek(plan_id, now, ttl)?;
        let mut plans = self.plans.lock().unwrap_or_else(|e| e.into_inner());
        match plans.get_mut(plan_id) {
            Some(stored) if !stored.used => {
                stored.used = true;
                Ok(plan)
            }
            _ => Err(ToolError::Invalid(format!("plan {plan_id} was already used; call plan_sweep again"))),
        }
    }
}
