//! Configuration of a user peer that asks all its owners, itself included (ADR 0073): one entry per shard, four, eight or sixteen of them (ADR 0083).
use super::lab_network;
use mesh_model::Result;
use serde_json::Value;
use std::{
    io::Read,
    net::SocketAddr,
    path::{Path, PathBuf},
};
pub struct Owner {
    pub shard: usize,
    pub address: SocketAddr,
    pub trust: PathBuf,
}
pub struct Configuration {
    pub mode: String,
    pub owners: Vec<Owner>,
}
pub fn load(path: &Path, private: bool) -> Result<Configuration> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(16 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 16 * 1024 {
        return Err("owner config exceeds byte bound".into());
    }
    parse(&serde_json::from_slice(&bytes)?, private)
}
pub fn parse(v: &Value, private: bool) -> Result<Configuration> {
    if v.as_object().is_none_or(|x| x.len() != 3) || v["format"] != "mesh-resident-all-v1" {
        return Err("invalid all-owner config".into());
    }
    let mode = v["transport"]
        .as_str()
        .filter(|x| *x == "persistent")
        .ok_or("invalid resident transport")?;
    let array = v["owners"]
        .as_array()
        .filter(|x| matches!(x.len(), 4 | 8 | 16))
        .ok_or("four, eight or sixteen owners required")?;
    let mut owners = Vec::new();
    for w in array {
        if w.as_object().is_none_or(|x| x.len() != 3) {
            return Err("unknown owner fields".into());
        }
        let shard = usize::try_from(w["shard"].as_u64().ok_or("invalid shard")?)?;
        if shard >= array.len() {
            return Err("owner shard outside the ring".into());
        }
        let address =
            lab_network::endpoint(w["address"].as_str().ok_or("missing address")?, private)?;
        let trust = w["trust_cert"]
            .as_str()
            .filter(|x| !x.is_empty() && x.len() <= 4096)
            .ok_or("missing trust certificate")?
            .into();
        owners.push(Owner {
            shard,
            address,
            trust,
        });
    }
    owners.sort_unstable_by_key(|w| w.shard);
    for i in 0..owners.len() {
        if owners[i].shard != i || owners[..i].iter().any(|w| w.address == owners[i].address) {
            return Err("duplicate/missing shard or address".into());
        }
    }
    Ok(Configuration {
        mode: mode.into(),
        owners,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn good() -> Value {
        serde_json::json!({"format":"mesh-resident-all-v1","transport":"persistent","owners":[
            {"shard":2,"address":"127.0.0.1:3","trust_cert":"c"},{"shard":0,"address":"127.0.0.1:1","trust_cert":"a"},
            {"shard":3,"address":"127.0.0.1:4","trust_cert":"d"},{"shard":1,"address":"127.0.0.1:2","trust_cert":"b"}]})
    }
    #[test]
    fn four_owners_are_read_in_shard_order_and_anything_else_is_refused() {
        let eight = |order: &[usize]| {
            serde_json::json!({"format":"mesh-resident-all-v1","transport":"persistent","owners":
                order.iter().map(|i| serde_json::json!({"shard":i,"address":format!("127.0.0.1:{}", i + 1),"trust_cert":format!("c{i}")})).collect::<Vec<_>>()})
        };
        let config = parse(&eight(&[5, 0, 7, 1, 6, 2, 4, 3]), false).unwrap();
        assert_eq!(
            config.owners.iter().map(|o| o.shard).collect::<Vec<_>>(),
            [0, 1, 2, 3, 4, 5, 6, 7]
        );
        assert_eq!(config.owners[6].trust, PathBuf::from("c6"));
        // A shard of a ring of four is out of the ring of eight if it is 8, and a ring that skips a shard is refused.
        assert!(parse(&eight(&[0, 1, 2, 3, 4, 5, 6, 8]), false).is_err());
        assert!(parse(&eight(&[0, 1, 2, 3, 4, 5, 6, 6]), false).is_err());
        let config = parse(&good(), false).unwrap();
        assert_eq!(
            config.owners.iter().map(|o| o.shard).collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        assert_eq!(config.owners[0].trust, PathBuf::from("a"));
        let mut missing = good();
        missing["owners"].as_array_mut().unwrap().pop();
        let mut repeated = good();
        repeated["owners"][0]["shard"] = 0.into();
        let mut same_address = good();
        same_address["owners"][0]["address"] = "127.0.0.1:1".into();
        let mut fifth_shard = good();
        fifth_shard["owners"][0]["shard"] = 4.into();
        let mut three = good();
        three["owners"].as_array_mut().unwrap().pop();
        let mut five = good();
        five["owners"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({"shard":4,"address":"127.0.0.1:5","trust_cert":"e"}));
        let mut quic = good();
        quic["transport"] = "quic".into();
        let mut extra = good();
        extra["more"] = 1.into();
        let mut field = good();
        field["owners"][0]["extra"] = 1.into();
        for bad in [
            missing,
            three,
            five,
            repeated,
            same_address,
            fifth_shard,
            quic,
            extra,
            field,
        ] {
            assert!(parse(&bad, false).is_err());
        }
    }
}
