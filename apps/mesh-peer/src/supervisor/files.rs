//! The node files of a PC's folder: which files of a ring of 16 are there whole, and of which model.
use super::plan::FILES;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// What a node file begins and ends with (`mesh_model::qwen36`).
const START: &[u8; 8] = b"MESHQ36\x01";
const END: &[u8; 8] = b"MESHQ36.";
const LONGEST_HEADER: u32 = 1 << 20;

/// What a model's files have in common: a hash of their header without the node's number. Files of another model, or written another way, never make up one ring.
pub type Model = u64;

/// The name of file `file` of 16. The only names the supervisor reads or writes: nothing a peer sends names a file.
pub fn name(file: usize) -> String {
    format!("node-{file:02}-of-{FILES:02}.bundle")
}

/// Whether `path` is the whole file of node `file` of 16, and of which model: its beginning, its header and its end are read, not its contents.
pub fn look(path: &Path, file: usize) -> Result<Model, String> {
    let wrong = |what: &str| format!("{}: {what}", name(file));
    let mut input = File::open(path).map_err(|e| wrong(&e.to_string()))?;
    let mut start = [0_u8; 12];
    input
        .read_exact(&mut start)
        .map_err(|_| wrong("shorter than a node file"))?;
    if &start[..8] != START {
        return Err(wrong("not a node file"));
    }
    let length = u32::from_le_bytes(start[8..].try_into().expect("four bytes"));
    if length > LONGEST_HEADER {
        return Err(wrong("its header is too long"));
    }
    let mut header = vec![0_u8; length as usize];
    input
        .read_exact(&mut header)
        .map_err(|_| wrong("it ends in its header"))?;
    let mut header: BTreeMap<String, Value> =
        serde_json::from_slice(&header).map_err(|_| wrong("its header does not read"))?;
    let (me, nodes) = (
        header.remove("me").and_then(|v| v.as_u64()),
        header.get("nodes").and_then(Value::as_u64),
    );
    if me != Some(file as u64) || nodes != Some(FILES as u64) {
        return Err(wrong("it is the file of another place"));
    }
    let mut end = [0_u8; 8];
    input
        .seek(SeekFrom::End(-8))
        .and_then(|_| input.read_exact(&mut end))
        .map_err(|_| wrong("it has no end"))?;
    if &end != END {
        return Err(wrong("it is not whole"));
    }
    let digest = Sha256::digest(serde_json::to_vec(&header).map_err(|e| wrong(&e.to_string()))?);
    Ok(u64::from_le_bytes(
        digest[..8].try_into().expect("eight bytes"),
    ))
}

/// The files a folder holds of one model.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Holding {
    pub mask: u16,
    pub model: Option<Model>,
    /// The length of each file held.
    pub bytes: [u64; FILES],
    /// What is there under a node file's name and is not used, and why.
    pub unused: Vec<String>,
}

/// Looks at the folder. Of files of several models, those of the model with the most files count (`prefer` first among equals).
pub fn scan(folder: &Path, prefer: Option<Model>) -> Holding {
    let (mut found, mut unused) = (Vec::new(), Vec::new());
    for file in 0..FILES {
        let path = folder.join(name(file));
        let Ok(data) = std::fs::metadata(&path) else {
            continue;
        };
        match look(&path, file) {
            Ok(model) => found.push((file, model, data.len())),
            Err(why) => unused.push(why),
        }
    }
    let mut count: BTreeMap<Model, usize> = BTreeMap::new();
    for &(_, model, _) in &found {
        *count.entry(model).or_default() += 1;
    }
    let model = count
        .iter()
        .max_by_key(|&(&model, &n)| (n, Some(model) == prefer, std::cmp::Reverse(model)))
        .map(|(&model, _)| model);
    let mut holding = Holding {
        model,
        unused,
        ..Holding::default()
    };
    for (file, of, bytes) in found {
        if Some(of) == model {
            holding.mask |= 1 << file;
            holding.bytes[file] = bytes;
        } else {
            holding.unused.push(format!(
                "{}: of another model than the other files",
                name(file)
            ));
        }
    }
    holding
}

/// A node file for tests: the header of file `file` of a model told apart by `model`, `body` bytes, the end.
#[cfg(test)]
pub(crate) fn pretend(folder: &Path, file: usize, model: &str, body: usize) {
    let header =
        serde_json::to_vec(&serde_json::json!({"blocks": model, "me": file, "nodes": FILES}))
            .expect("a header");
    let mut bytes = START.to_vec();
    bytes.extend((header.len() as u32).to_le_bytes());
    bytes.extend(header);
    bytes.extend((0..body).map(|i| (i * 31 + file) as u8));
    bytes.extend(END);
    std::fs::write(folder.join(name(file)), bytes).expect("a pretend node file");
}

/// A folder of its own for a test.
#[cfg(test)]
pub(crate) fn test_folder(what: &str) -> std::path::PathBuf {
    let folder =
        std::env::temp_dir().join(format!("ring-supervisor-{what}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).expect("a test folder");
    folder
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_whole_files_of_one_model_count() {
        let folder = test_folder("scan");
        for file in [0, 1, 5] {
            pretend(&folder, file, "LLLF", 100);
        }
        pretend(&folder, 7, "another", 100);
        // a file cut short, one under another's name, one that is no node file
        pretend(&folder, 9, "LLLF", 100);
        let whole = std::fs::read(folder.join(name(9))).unwrap();
        std::fs::write(folder.join(name(9)), &whole[..whole.len() - 3]).unwrap();
        std::fs::copy(folder.join(name(0)), folder.join(name(2))).unwrap();
        std::fs::write(folder.join(name(3)), b"nothing").unwrap();
        let holding = scan(&folder, None);
        assert_eq!(holding.mask, 0b10_0011);
        assert_eq!(
            holding.bytes[1],
            std::fs::metadata(folder.join(name(1))).unwrap().len()
        );
        assert_eq!(holding.unused.len(), 4, "{:?}", holding.unused);
        assert_eq!(holding.model, Some(look(&folder.join(name(5)), 5).unwrap()));
        std::fs::remove_dir_all(folder).unwrap();
    }
}
