//! Bounded, pinned two-provider configuration shared by laboratory adapters.
use super::lab_network;
use mesh_model::Result;
use serde_json::Value;
use std::{
    fs::File,
    io::Read,
    net::SocketAddr,
    path::{Path, PathBuf},
};
pub struct Worker {
    pub address: SocketAddr,
    pub trust: PathBuf,
    pub shard: u32,
}
pub fn config(path: &Path, private: bool) -> Result<(String, [Worker; 2])> {
    let mut raw = Vec::new();
    File::open(path)?
        .take(16 * 1024 + 1)
        .read_to_end(&mut raw)?;
    if raw.len() > 16 * 1024 {
        return Err("multi-provider configuration exceeds bound".into());
    }
    parse_config(&serde_json::from_slice(&raw)?, private)
}
pub fn parse_config(v: &Value, private: bool) -> Result<(String, [Worker; 2])> {
    if v.as_object().is_none_or(|m| m.len() != 3) || v["format"] != "mesh-multi-provider-v1" {
        return Err("unsupported multi-provider configuration".into());
    }
    let mode = v["transport"].as_str().ok_or("missing transport")?;
    if !matches!(mode, "tls" | "persistent" | "quic") {
        return Err("invalid expert transport".into());
    }
    let values = v["workers"].as_array().ok_or("missing worker array")?;
    if values.len() != 2 {
        return Err("requires exactly two remote shards".into());
    }
    let mut workers = Vec::new();
    for value in values {
        if value.as_object().is_none_or(|m| m.len() != 3) {
            return Err("invalid worker fields".into());
        }
        let shard = u32::try_from(value["shard"].as_u64().ok_or("invalid shard")?)?;
        if !matches!(shard, 0 | 2) {
            return Err("only even shards zero/two are remote".into());
        }
        let trust = value["trust_cert"]
            .as_str()
            .filter(|s| !s.is_empty() && s.len() <= 4096)
            .ok_or("missing trust certificate")?;
        workers.push(Worker {
            address: lab_network::endpoint(
                value["address"].as_str().ok_or("missing address")?,
                private,
            )?,
            trust: trust.into(),
            shard,
        });
    }
    workers.sort_unstable_by_key(|w| w.shard);
    if workers[0].shard == workers[1].shard || workers[0].address == workers[1].address {
        return Err("duplicate shard/address".into());
    }
    Ok((mode.into(), workers.try_into().map_err(|_| "worker count")?))
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn valid() -> Value {
        json!({"format":"mesh-multi-provider-v1","transport":"tls","workers":[{"shard":0,"address":"127.0.0.1:19181","trust_cert":"one.der"},{"shard":2,"address":"127.0.0.1:19182","trust_cert":"two.der"}]})
    }
    #[test]
    fn config_rejects_missing_duplicate_and_public_workers() {
        assert!(parse_config(&valid(), false).is_ok());
        for mutate in 0..6 {
            let mut v = valid();
            match mutate {
                0 => v["workers"][1]["shard"] = json!(0),
                1 => v["workers"][1]["address"] = json!("127.0.0.1:19181"),
                2 => v["workers"][0]["address"] = json!("8.8.8.8:1"),
                3 => v["transport"] = json!("udp"),
                4 => v["workers"] = json!([]),
                _ => v["workers"][0]["shard"] = json!(1),
            }
            assert!(parse_config(&v, false).is_err());
        }
    }
}
