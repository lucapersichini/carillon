//! Row shard of the vocabulary projection held by an owner (ADR 0066, stage 1).
use mesh_model::{Checkpoint, Result};
use mesh_peer::dense_rows::{DenseRows, matrix};
use serde_json::Value;
use std::{fs::File, io::Read, path::Path};
const MIB: usize = 1024 * 1024;
/// Bundles list the shard that each owner holds; absent unless the campaign shards the head.
const LISTING: &str = "head-rows.json";
fn digest(text: &str) -> Result<[u8; 32]> {
    if text.len() != 64 || !text.is_ascii() {
        return Err("invalid SHA256".into());
    }
    let mut result = [0; 32];
    for (i, byte) in result.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16)?;
    }
    Ok(result)
}
/// The rows of the vocabulary head that `shard` owns, if the shard directory lists any. The file is
/// verified against the listed SHA-256 and must be the canonical name, shape and position; `cols` is the hidden size of the model
/// (the listing must say the same), the vocabulary is the listing's.
pub fn load(root: &Path, shard: usize, cols: usize) -> Result<Option<DenseRows>> {
    let path = root.join(LISTING);
    if !path.exists() {
        return Ok(None);
    }
    let mut bytes = Vec::new();
    File::open(&path)?
        .take((MIB + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MIB {
        return Err("head row listing byte limit".into());
    }
    let listing: Value = serde_json::from_slice(&bytes)?;
    let vocabulary = listing["vocabulary"]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| (1..=1 << 20).contains(n));
    if listing["schema"] != "mesh-head-rows-v1"
        || listing["matrix"] != "lm_head.weight"
        || listing["cols"].as_u64() != Some(cols as u64)
        || vocabulary.is_none()
    {
        return Err("unsupported head row listing".into());
    }
    let vocabulary = vocabulary.unwrap_or(0);
    let Some(entry) = listing["shards"]
        .as_array()
        .and_then(|all| all.iter().find(|e| e["shard"] == shard))
    else {
        return Ok(None);
    };
    let file = format!("head-rows-{shard}.safetensors");
    let rows = usize::try_from(entry["rows"].as_u64().ok_or("missing rows")?)?;
    let start = usize::try_from(entry["row_start"].as_u64().ok_or("missing row start")?)?;
    if entry["file"] != file.as_str()
        || entry["name"] != "lm_head.rows"
        || rows == 0
        || start.checked_add(rows).is_none_or(|end| end > vocabulary)
    {
        return Err("noncanonical head row entry".into());
    }
    let expected = digest(entry["sha256"].as_str().ok_or("missing digest")?)?;
    // The file holds `rows * cols` BF16 words and a small header.
    let limit = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_add(MIB))
        .ok_or("head rows byte overflow")?;
    let mut tensors = Checkpoint::open(&root.join(&file), expected, limit)?
        .bf16_matrices(&["lm_head.rows"], limit)?;
    let weights = tensors.pop().ok_or("missing head rows")?;
    if weights.rows() != rows || weights.cols() != cols {
        return Err("head row shape mismatch".into());
    }
    Ok(Some(DenseRows::new(
        matrix::VOCABULARY_HEAD,
        start,
        weights,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::time::{SystemTime, UNIX_EPOCH};
    const ROWS: usize = 16;
    /// Bytes laid out exactly as `write_head_rows` of the cloud adapter writes them.
    fn rows_file(rows: usize) -> Vec<u8> {
        let words: Vec<u8> = (0..rows * 2048)
            .flat_map(|i| {
                ((((i as u32).wrapping_mul(2654435761) >> 16) as u16 & 0x807f) | 0x3c00)
                    .to_le_bytes()
            })
            .collect();
        let header = format!(
            "{{\"lm_head.rows\":{{\"dtype\":\"BF16\",\"shape\":[{rows},2048],\"data_offsets\":[0,{}]}}}}",
            words.len()
        );
        let mut header = header.into_bytes();
        while header.len() % 8 != 0 {
            header.push(b' ');
        }
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(words);
        file
    }
    fn hex(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }
    fn directory(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("mesh-head-rows-{tag}-{nanos}"));
        std::fs::create_dir_all(&path).unwrap();
        path
    }
    fn listing(shard: usize, file: &str, sha: &str, start: usize, rows: usize) -> String {
        format!(
            "{{\"schema\":\"mesh-head-rows-v1\",\"matrix\":\"lm_head.weight\",\"cols\":2048,\"vocabulary\":50304,\"shards\":[{{\"shard\":{shard},\"file\":\"{file}\",\"name\":\"lm_head.rows\",\"row_start\":{start},\"rows\":{rows},\"sha256\":\"{sha}\"}}]}}"
        )
    }
    #[test]
    fn a_listed_shard_loads_verified_and_anything_else_is_refused_or_absent() {
        let dir = directory("ok");
        let file = rows_file(ROWS);
        std::fs::write(dir.join("head-rows-2.safetensors"), &file).unwrap();
        // No listing: nothing to serve, not an error.
        assert!(load(&dir, 2, 2048).unwrap().is_none());
        let good = listing(2, "head-rows-2.safetensors", &hex(&file), 25152, ROWS);
        std::fs::write(dir.join(LISTING), &good).unwrap();
        let rows = load(&dir, 2, 2048).unwrap().unwrap();
        assert_eq!(
            (rows.matrix(), rows.row_start(), rows.rows(), rows.cols()),
            (matrix::VOCABULARY_HEAD, 25152, ROWS, 2048)
        );
        assert_eq!(rows.payload_bytes(), ROWS * 2048 * 2);
        // A shard the listing does not name holds no rows.
        assert!(load(&dir, 1, 2048).unwrap().is_none());
        for (what, text) in [
            (
                "digest",
                listing(2, "head-rows-2.safetensors", &hex(b"other"), 25152, ROWS),
            ),
            (
                "file name",
                listing(2, "head-rows-3.safetensors", &hex(&file), 25152, ROWS),
            ),
            (
                "row count",
                listing(2, "head-rows-2.safetensors", &hex(&file), 25152, ROWS + 1),
            ),
            (
                "range",
                listing(2, "head-rows-2.safetensors", &hex(&file), 50300, ROWS),
            ),
            (
                "empty",
                listing(2, "head-rows-2.safetensors", &hex(&file), 0, 0),
            ),
            ("schema", good.replace("mesh-head-rows-v1", "other")),
            // A vocabulary that ends before the rows do.
            ("vocabulary", good.replace("50304", "25160")),
        ] {
            std::fs::write(dir.join(LISTING), text).unwrap();
            assert!(load(&dir, 2, 2048).is_err(), "{what}");
        }
        // The width is the model's: the same listing for a model of another hidden size is refused.
        std::fs::write(dir.join(LISTING), &good).unwrap();
        assert!(load(&dir, 2, 1024).is_err(), "width");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
