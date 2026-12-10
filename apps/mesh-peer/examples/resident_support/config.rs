use super::lab_network;
use mesh_model::Result;
use serde_json::Value;
use std::{
    io::Read,
    net::SocketAddr,
    path::{Path, PathBuf},
};
pub struct Worker {
    pub shard: usize,
    pub address: SocketAddr,
    pub trust: PathBuf,
}
pub struct Configuration {
    pub mode: String,
    pub sessions: usize,
    pub workers: [Worker; 3],
}
pub fn load(path: &Path, private: bool) -> Result<Configuration> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(16 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 16 * 1024 {
        return Err("resident config exceeds byte bound".into());
    }
    parse(&serde_json::from_slice(&bytes)?, private)
}
pub fn parse(v: &Value, private: bool) -> Result<Configuration> {
    if v.as_object().is_none_or(|x| x.len() != 4) || v["format"] != "mesh-resident-four-v1" {
        return Err("invalid four-peer config".into());
    }
    let mode = v["transport"]
        .as_str()
        .filter(|x| matches!(*x, "persistent" | "quic"))
        .ok_or("invalid resident transport")?;
    let sessions = usize::try_from(
        v["worker_sessions"]
            .as_u64()
            .ok_or("missing session bound")?,
    )?;
    if !(1..=256).contains(&sessions) {
        return Err("session bound must be1..256".into());
    }
    let array = v["workers"]
        .as_array()
        .filter(|x| x.len() == 3)
        .ok_or("exactly three remote shards required")?;
    let mut workers = Vec::new();
    for w in array {
        if w.as_object().is_none_or(|x| x.len() != 3) {
            return Err("unknown worker fields".into());
        }
        let shard = usize::try_from(w["shard"].as_u64().ok_or("invalid shard")?)?;
        if !(1..=3).contains(&shard) {
            return Err("remote shard must be1..3".into());
        }
        let address =
            lab_network::endpoint(w["address"].as_str().ok_or("missing address")?, private)?;
        let trust = w["trust_cert"]
            .as_str()
            .filter(|x| !x.is_empty() && x.len() <= 4096)
            .ok_or("missing trust certificate")?
            .into();
        workers.push(Worker {
            shard,
            address,
            trust,
        });
    }
    workers.sort_unstable_by_key(|w| w.shard);
    for i in 0..3 {
        if workers[i].shard != i + 1 || workers[..i].iter().any(|w| w.address == workers[i].address)
        {
            return Err("duplicate/missing shard or address".into());
        }
    }
    Ok(Configuration {
        mode: mode.into(),
        sessions,
        workers: workers.try_into().map_err(|_| "worker count")?,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_missing_duplicate_and_untrusted_endpoints() {
        let good = serde_json::json!({"format":"mesh-resident-four-v1","transport":"persistent","worker_sessions":16,"workers":[{"shard":1,"address":"127.0.0.1:1","trust_cert":"one.der"},{"shard":2,"address":"127.0.0.1:2","trust_cert":"two.der"},{"shard":3,"address":"127.0.0.1:3","trust_cert":"three.der"}]});
        assert!(parse(&good, false).is_ok());
        for i in 0..4 {
            let mut v = good.clone();
            match i {
                0 => v["workers"][2]["shard"] = 1.into(),
                1 => v["workers"][2]["address"] = "127.0.0.1:1".into(),
                2 => v["workers"][0]["address"] = "8.8.8.8:1".into(),
                _ => v["worker_sessions"] = 0.into(),
            };
            assert!(parse(&v, false).is_err());
        }
    }
}
