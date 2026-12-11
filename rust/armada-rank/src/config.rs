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

use std::fmt;

use crate::job::Channel;

/// Connection settings for one rank, read from env with no fallbacks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Connection {
    pub redis_host: String,
    pub redis_port: i32,
    pub redis_namespace: String,
    pub max_timeout_ms: i32,
    pub nonblocking: bool,
    pub enable_ping: bool,
    pub rendezvous: Option<(String, i32)>,
    pub listen_port: Option<i32>,
    pub advertise_host: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    Missing(&'static str),
    Invalid { var: &'static str, value: String, expected: &'static str },
    ChannelNotBuilt(Channel),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Missing(var) => write!(f, "{var} is not set and has no default"),
            ConfigError::Invalid { var, value, expected } => {
                write!(f, "{var}={value:?} is invalid; expected {expected}")
            }
            ConfigError::ChannelNotBuilt(Channel::Redis) => write!(
                f,
                "the Redis mailbox channel is not wired into the Cylon Rust communicator yet; use direct-redis"
            ),
            ConfigError::ChannelNotBuilt(channel) => {
                write!(f, "the {channel} is not available in armada-rank yet; use direct-redis")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

pub fn connection_from_env(channel: Channel) -> Result<Connection, ConfigError> {
    connection_from(channel, &|k| std::env::var(k).ok())
}

pub fn connection_from(
    channel: Channel,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Connection, ConfigError> {
    if !matches!(channel, Channel::DirectRedis | Channel::Direct) {
        return Err(ConfigError::ChannelNotBuilt(channel));
    }
    let rendezvous = if channel == Channel::Direct {
        Some((required(env, "TCPUNCH_HOST")?, port(env, "TCPUNCH_PORT")?))
    } else {
        None
    };
    let redis_host = required(env, "REDIS_HOST")?;
    let redis_port = port(env, "REDIS_PORT")?;
    let redis_namespace = required(env, "CYLON_REDIS_NAMESPACE")?;
    let max_timeout_ms = positive(env, "FMI_MAX_TIMEOUT")?;
    let nonblocking = boolean(env, "FMI_NONBLOCKING")?;
    let enable_ping = boolean(env, "FMI_ENABLE_PING")?;
    let listen_port = if channel == Channel::DirectRedis {
        Some(port(env, "ARMADA_LISTEN_PORT")?)
    } else {
        None
    };
    Ok(Connection {
        redis_host,
        redis_port,
        redis_namespace,
        max_timeout_ms,
        nonblocking,
        enable_ping,
        rendezvous,
        listen_port,
        advertise_host: env("ARMADA_ADVERTISE_HOST").filter(|v| !v.trim().is_empty()),
    })
}

fn required(env: &dyn Fn(&str) -> Option<String>, var: &'static str) -> Result<String, ConfigError> {
    env(var).filter(|v| !v.trim().is_empty()).ok_or(ConfigError::Missing(var))
}

fn port(env: &dyn Fn(&str) -> Option<String>, var: &'static str) -> Result<i32, ConfigError> {
    let value = required(env, var)?;
    value
        .parse::<u16>()
        .ok()
        .filter(|p| *p > 0)
        .map(i32::from)
        .ok_or(ConfigError::Invalid { var, value, expected: "a port between 1 and 65535" })
}

fn positive(env: &dyn Fn(&str) -> Option<String>, var: &'static str) -> Result<i32, ConfigError> {
    let value = required(env, var)?;
    value
        .parse::<i32>()
        .ok()
        .filter(|v| *v > 0)
        .ok_or(ConfigError::Invalid { var, value, expected: "a positive integer" })
}

fn boolean(env: &dyn Fn(&str) -> Option<String>, var: &'static str) -> Result<bool, ConfigError> {
    let value = required(env, var)?;
    match value.to_ascii_lowercase().as_str() {
        "1" | "true" => Ok(true),
        "0" | "false" => Ok(false),
        _ => Err(ConfigError::Invalid { var, value, expected: "true, false, 1 or 0" }),
    }
}