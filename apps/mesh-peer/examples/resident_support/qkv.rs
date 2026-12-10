//! Rows of the query, key and value matrices that an owner serves besides its experts (ADR 0075). Owner `shard` of `parts` holds
//! rows `shard * rows / parts .. (shard + 1) * rows / parts` of the three matrices of every layer (`rows` is 2,048 for the three in OLMoE; the
//! query of Qwen3-30B-A3B has 4,096 and the key and the value 512), stacked as one matrix (the rows of the query, then those of the key, then
//! those of the value), so that one `ProjectRows` request returns all three slices.
use super::bundles::{MIB, names, open};
use super::model::read_manifest;
use mesh_engine::bf16::Bf16Tensor;
use mesh_model::Result;
use mesh_peer::dense_rows::{DenseRows, matrix};
use std::path::Path;
/// Part `shard` of `parts` of each of the three matrices, stacked q, k, v: the matrices have the same width, the key and the value the same
/// number of rows, and the rows of each are a multiple of `parts`.
pub fn stack_rows(shard: usize, parts: usize, matrices: &[Bf16Tensor; 3]) -> Result<Bf16Tensor> {
    let (query, key, cols) = (matrices[0].rows(), matrices[1].rows(), matrices[0].cols());
    if parts == 0
        || shard >= parts
        || query == 0
        || key == 0
        || !query.is_multiple_of(parts)
        || !key.is_multiple_of(parts)
        || matrices[2].rows() != key
        || matrices.iter().any(|m| m.cols() != cols)
    {
        return Err("the query, key and value matrices do not split into equal row ranges".into());
    }
    let rows = query / parts + 2 * (key / parts);
    let mut words = Vec::with_capacity(rows * cols);
    for m in matrices {
        let part = m.rows() / parts;
        words.extend_from_slice(&m.bits()[shard * part * cols..(shard + 1) * part * cols]);
    }
    Ok(Bf16Tensor::new(rows, cols, words, rows * cols * 2)?)
}

/// The rows of the three matrices of every layer that `shard` of `parts` serves, taken from the dense bundles of the checkpoint
/// (verified against the manifest, as the session peer does). A directory that holds no dense bundles (an owner that is not also a
/// session peer) serves none.
pub fn load(root: &Path, shard: usize, parts: usize) -> Result<Vec<DenseRows>> {
    load_as(root, shard, parts, matrix::attention_qkv_of)
}

/// `load` for the prompt's rows when they are split among other owners than the decode steps' (ADR 0090): the same rows of the same bundles,
/// held under the identifiers of the prompt.
pub fn load_prompt(root: &Path, shard: usize, parts: usize) -> Result<Vec<DenseRows>> {
    load_as(root, shard, parts, matrix::attention_qkv_prompt_of)
}

fn load_as(
    root: &Path,
    shard: usize,
    parts: usize,
    id: fn(usize, usize) -> u32,
) -> Result<Vec<DenseRows>> {
    if shard >= parts {
        return Err("owner shard out of range".into());
    }
    if !root.join("full-checkpoint.json").is_file() {
        return Ok(Vec::new());
    }
    let manifest = read_manifest(root)?;
    let layers = manifest["layers"].as_array().ok_or("missing layers")?;
    let mut rows = Vec::with_capacity(layers.len());
    for (layer, entry) in layers.iter().enumerate() {
        let d = &entry["attention"];
        let file = format!("layer-{layer}-attention.safetensors");
        let selection = names(d, 4)?;
        let all = open(root, d, &file)?.bf16_matrices(&selection[..3], 64 * MIB)?;
        let all: [Bf16Tensor; 3] = all.try_into().map_err(|_| "projection count")?;
        rows.push(DenseRows::new(
            id(layers.len(), layer),
            0,
            stack_rows(shard, parts, &all)?,
        ));
    }
    Ok(rows)
}

/// Rows `shard * rows / parts ..` of one matrix, `rows / parts` of them in order (ADR 0086).
pub fn slice_rows(shard: usize, parts: usize, matrix: &Bf16Tensor) -> Result<Bf16Tensor> {
    let (rows, cols) = (matrix.rows(), matrix.cols());
    if parts == 0 || shard >= parts || rows == 0 || !rows.is_multiple_of(parts) {
        return Err("the output matrix does not split into equal row ranges".into());
    }
    let part = rows / parts;
    Ok(Bf16Tensor::new(
        part,
        cols,
        matrix.bits()[shard * part * cols..(shard + 1) * part * cols].to_vec(),
        part * cols * 2,
    )?)
}

/// The rows of the output projection of every layer's attention that `shard` of `parts` serves (ADR 0086), taken from the dense
/// bundles of the checkpoint like the query, key and value rows. A directory that holds no dense bundles serves none.
pub fn load_out(root: &Path, shard: usize, parts: usize) -> Result<Vec<DenseRows>> {
    if shard >= parts {
        return Err("owner shard out of range".into());
    }
    if !root.join("full-checkpoint.json").is_file() {
        return Ok(Vec::new());
    }
    let manifest = read_manifest(root)?;
    let layers = manifest["layers"].as_array().ok_or("missing layers")?;
    let mut rows = Vec::with_capacity(layers.len());
    for (layer, entry) in layers.iter().enumerate() {
        let d = &entry["attention"];
        let file = format!("layer-{layer}-attention.safetensors");
        let selection = names(d, 4)?;
        let output = open(root, d, &file)?
            .bf16_matrices(&selection[3..4], 64 * MIB)?
            .pop()
            .ok_or("projection count")?;
        let part = output.rows() / parts;
        rows.push(DenseRows::new(
            matrix::attention_out_of(layers.len(), layer),
            shard * part,
            slice_rows(shard, parts, &output)?,
        ));
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_engine::bf16::Bf16Kernel;
    /// The output matrix split into 1, 2, 8 and 16 ranges: every range times the input joins, in order, into the whole projection.
    #[test]
    fn the_ranges_of_the_output_matrix_join_into_the_whole_projection_bit_for_bit() {
        let whole = tensor(7);
        let input: Vec<f32> = (0..COLS).map(|i| ((i * 5 % 11) as f32 - 5.) / 4.).collect();
        let want = whole
            .project_threads(&input, ROWS * 4, Bf16Kernel::Auto, 1)
            .unwrap();
        for parts in [1, 2, 8, 16] {
            let mut joined = Vec::new();
            for shard in 0..parts {
                let range = slice_rows(shard, parts, &whole).unwrap();
                assert_eq!((range.rows(), range.cols()), (ROWS / parts, COLS));
                joined.extend(
                    range
                        .project_threads(&input, (ROWS / parts) * 4, Bf16Kernel::Auto, 2)
                        .unwrap(),
                );
            }
            assert_eq!(
                joined.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{parts} ranges"
            );
        }
        assert!(slice_rows(16, 16, &whole).is_err());
        assert!(slice_rows(0, 0, &whole).is_err());
        assert!(slice_rows(0, 3, &whole).is_err());
    }
    /// The ring of four of the first pilots.
    const PARTS: usize = 4;
    const ROWS: usize = 64;
    const COLS: usize = 96;
    fn tensor(salt: u32) -> Bf16Tensor {
        let words = (0..ROWS * COLS)
            .map(|i| {
                (((i as u32).wrapping_mul(2654435761).wrapping_add(salt * 97) >> 16) as u16
                    & 0x807f)
                    | 0x3c00
            })
            .collect();
        Bf16Tensor::new(ROWS, COLS, words, ROWS * COLS * 2).unwrap()
    }
    #[test]
    fn the_four_stacks_hold_each_matrix_once_in_row_order_and_anything_else_is_refused() {
        let all = [tensor(1), tensor(2), tensor(3)];
        let input: Vec<f32> = (0..COLS).map(|i| ((i * 7 % 13) as f32 - 6.) / 3.).collect();
        let whole: Vec<Vec<f32>> = all
            .iter()
            .map(|m| {
                m.project_threads(&input, ROWS * 4, Bf16Kernel::Auto, 1)
                    .unwrap()
            })
            .collect();
        let part = ROWS / PARTS;
        for shard in 0..PARTS {
            let stack = stack_rows(shard, PARTS, &all).unwrap();
            assert_eq!((stack.rows(), stack.cols()), (3 * part, COLS));
            let out = stack
                .project_threads(&input, 3 * part * 4, Bf16Kernel::Auto, 2)
                .unwrap();
            for (which, whole) in whole.iter().enumerate() {
                assert_eq!(
                    out[which * part..(which + 1) * part]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    whole[shard * part..(shard + 1) * part]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    "shard {shard} matrix {which}"
                );
            }
        }
        assert!(stack_rows(PARTS, PARTS, &all).is_err());
        assert!(stack_rows(0, 0, &all).is_err());
        let other =
            Bf16Tensor::new(ROWS - 4, COLS, vec![0x3c00; (ROWS - 4) * COLS], 1 << 20).unwrap();
        assert!(stack_rows(0, PARTS, &[tensor(1), tensor(2), other]).is_err());
        let odd = || Bf16Tensor::new(6, COLS, vec![0x3c00; 6 * COLS], 1 << 20).unwrap();
        assert!(stack_rows(0, PARTS, &[odd(), odd(), odd()]).is_err());
    }
    /// Eight owners (ADR 0083): each holds an eighth of every matrix, in row order.
    #[test]
    fn the_eight_stacks_hold_each_matrix_once_in_row_order() {
        let all = [tensor(1), tensor(2), tensor(3)];
        let input: Vec<f32> = (0..COLS).map(|i| ((i * 7 % 13) as f32 - 6.) / 3.).collect();
        let whole: Vec<Vec<f32>> = all
            .iter()
            .map(|m| {
                m.project_threads(&input, ROWS * 4, Bf16Kernel::Auto, 1)
                    .unwrap()
            })
            .collect();
        let part = ROWS / 8;
        for shard in 0..8 {
            let stack = stack_rows(shard, 8, &all).unwrap();
            assert_eq!((stack.rows(), stack.cols()), (3 * part, COLS));
            let out = stack
                .project_threads(&input, 3 * part * 4, Bf16Kernel::Auto, 2)
                .unwrap();
            for (which, whole) in whole.iter().enumerate() {
                assert_eq!(
                    out[which * part..(which + 1) * part]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    whole[shard * part..(shard + 1) * part]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    "shard {shard} matrix {which}"
                );
            }
        }
        assert!(stack_rows(8, 8, &all).is_err());
        // 64 rows do not split in three.
        assert!(stack_rows(0, 3, &all).is_err());
    }
    /// Grouped attention (Qwen3-30B-A3B in small): a query of 8 rows and a key and a value of 2, split among 2 owners, stack as 4 + 1 + 1 rows.
    #[test]
    fn a_query_with_more_rows_than_the_key_and_the_value_stacks_each_in_its_own_range() {
        let matrix = |rows: usize, salt: u16| {
            let words: Vec<u16> = (0..rows * 4)
                .map(|i| 0x3c00 + salt * 16 + i as u16)
                .collect();
            Bf16Tensor::new(rows, 4, words, rows * 4 * 2).unwrap()
        };
        let all = [matrix(8, 1), matrix(2, 2), matrix(2, 3)];
        for shard in 0..2 {
            let stack = stack_rows(shard, 2, &all).unwrap();
            assert_eq!((stack.rows(), stack.cols()), (6, 4));
            let want: Vec<u16> = [(0, 4), (1, 1), (2, 1)]
                .iter()
                .flat_map(|&(which, part)| {
                    all[which].bits()[shard * part * 4..(shard + 1) * part * 4].to_vec()
                })
                .collect();
            assert_eq!(stack.bits().into_owned(), want);
        }
        // The key and the value must be alike, every matrix must split, and 3 owners split nothing here.
        assert!(stack_rows(0, 2, &[matrix(8, 1), matrix(2, 2), matrix(4, 3)]).is_err());
        assert!(stack_rows(0, 4, &[matrix(8, 1), matrix(2, 2), matrix(2, 3)]).is_err());
        assert!(stack_rows(0, 3, &all).is_err());
    }
    /// Sixteen owners (ADR 0084): each holds a sixteenth of every matrix, in row order.
    #[test]
    fn the_sixteen_stacks_hold_each_matrix_once_in_row_order() {
        let all = [tensor(1), tensor(2), tensor(3)];
        let input: Vec<f32> = (0..COLS).map(|i| ((i * 7 % 13) as f32 - 6.) / 3.).collect();
        let whole: Vec<Vec<f32>> = all
            .iter()
            .map(|m| {
                m.project_threads(&input, ROWS * 4, Bf16Kernel::Auto, 1)
                    .unwrap()
            })
            .collect();
        let part = ROWS / 16;
        for shard in 0..16 {
            let stack = stack_rows(shard, 16, &all).unwrap();
            assert_eq!((stack.rows(), stack.cols()), (3 * part, COLS));
            let out = stack
                .project_threads(&input, 3 * part * 4, Bf16Kernel::Auto, 2)
                .unwrap();
            for (which, whole) in whole.iter().enumerate() {
                assert_eq!(
                    out[which * part..(which + 1) * part]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    whole[shard * part..(shard + 1) * part]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    "shard {shard} matrix {which}"
                );
            }
        }
        assert!(stack_rows(16, 16, &all).is_err());
    }
    fn words(salt: u32) -> Vec<u16> {
        tensor(salt).bits().into_owned()
    }
    /// A safetensors file of the BF16 matrices `(name, words)`, each ROWS x COLS, laid out as the checkpoint converter writes them.
    fn safetensors(matrices: &[(&str, Vec<u16>)]) -> Vec<u8> {
        let size = ROWS * COLS * 2;
        let entries: Vec<String> = matrices
            .iter()
            .enumerate()
            .map(|(i, (name, _))| {
                format!(
                    "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{ROWS},{COLS}],\"data_offsets\":[{},{}]}}",
                    i * size,
                    (i + 1) * size
                )
            })
            .collect();
        let mut header = format!("{{{}}}", entries.join(",")).into_bytes();
        while header.len() % 8 != 0 {
            header.push(b' ');
        }
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        for (_, words) in matrices {
            file.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        }
        file
    }
    fn hex(bytes: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }
    /// A converted checkpoint directory reduced to what the loader reads: the manifest, the catalog it pins and the sixteen
    /// attention bundles of four matrices each (the real ones are 2048 x 2048).
    /// The catalog the manifest names must describe the model the manifest says (OLMoE's here).
    const CATALOG: &[u8] = br#"{"format":"mesh-gated-catalog-v1","normalization":"full-softmax","input_size":2048,"hidden_size":1024,"total_experts":1024,"top_k":8}"#;
    fn checkpoint(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("mesh-qkv-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("catalog.json"), CATALOG).unwrap();
        let layers: Vec<String> = (0..16u32)
            .map(|layer| {
                let file = format!("layer-{layer}-attention.safetensors");
                let bytes = safetensors(&[
                    ("q", words(layer * 4 + 1)),
                    ("k", words(layer * 4 + 2)),
                    ("v", words(layer * 4 + 3)),
                    ("o", words(layer * 4 + 4)),
                ]);
                std::fs::write(dir.join(&file), &bytes).unwrap();
                format!(
                    "{{\"attention\":{{\"file\":\"{file}\",\"sha256\":\"{}\",\"names\":[\"q\",\"k\",\"v\",\"o\"]}}}}",
                    hex(&bytes)
                )
            })
            .collect();
        let manifest = format!(
            "{{\"schema\":\"mesh-olmoe-full-v1\",\"model\":\"allenai/OLMoE-1B-7B-0924\",\"revision\":\"6d84c48581ece794365f2b8e9cfb043c68ade9c5\",\"tokenizer_sha256\":\"a094266ac6c4982efba277bc251349a5a6d6ad37efb39a2a90f53d8be2a40a40\",\"catalog_sha256\":\"{}\",\"layers\":[{}]}}",
            hex(CATALOG),
            layers.join(",")
        );
        std::fs::write(dir.join("full-checkpoint.json"), manifest).unwrap();
        dir
    }
    #[test]
    fn the_rows_of_every_layer_are_loaded_from_the_attention_bundles_and_a_tampered_bundle_is_refused()
     {
        let dir = checkpoint("ok");
        let input: Vec<f32> = (0..COLS).map(|i| ((i * 7 % 13) as f32 - 6.) / 3.).collect();
        let part = ROWS / PARTS;
        for shard in [0, 3] {
            let rows = load(&dir, shard, PARTS).unwrap();
            assert_eq!(rows.len(), 16);
            for (layer, held) in rows.iter().enumerate() {
                assert_eq!(
                    (held.matrix(), held.rows(), held.cols()),
                    (matrix::attention_qkv(layer), 3 * part, COLS)
                );
                let got = held.project(&input).unwrap();
                for which in 0..3 {
                    // The matrix `which` of this layer is the one that was written, whole.
                    let whole = tensor(layer as u32 * 4 + 1 + which as u32)
                        .project_threads(&input, ROWS * 4, mesh_engine::bf16::Bf16Kernel::Auto, 1)
                        .unwrap();
                    assert_eq!(
                        got[which * part..(which + 1) * part]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        whole[shard * part..(shard + 1) * part]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        "shard {shard} layer {layer} matrix {which}"
                    );
                }
            }
        }
        // One byte of one bundle changed: the digest of the manifest no longer matches and the owner does not start.
        let path = dir.join("layer-9-attention.safetensors");
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        std::fs::write(&path, bytes).unwrap();
        assert!(load(&dir, 1, PARTS).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn the_prompt_rows_of_sixteen_owners_are_the_same_rows_under_other_identifiers() {
        let dir = checkpoint("prompt");
        let input: Vec<f32> = (0..COLS).map(|i| ((i * 7 % 13) as f32 - 6.) / 3.).collect();
        let part = ROWS / 16;
        for shard in [0, 5, 15] {
            let decode = load(&dir, shard, 16).unwrap();
            let prompt = load_prompt(&dir, shard, 16).unwrap();
            assert_eq!(prompt.len(), 16);
            for (layer, (p, d)) in prompt.iter().zip(&decode).enumerate() {
                assert_eq!(
                    (p.matrix(), p.rows(), p.cols()),
                    (matrix::attention_qkv_prompt(layer), 3 * part, COLS)
                );
                assert_ne!(p.matrix(), d.matrix());
                assert_eq!(
                    p.project(&input)
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    d.project(&input)
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    "shard {shard} layer {layer}"
                );
            }
        }
        assert!(load_prompt(&dir, 16, 16).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn a_manifest_that_names_another_bundle_or_another_checkpoint_is_refused() {
        let dir = checkpoint("manifest");
        let text = std::fs::read_to_string(dir.join("full-checkpoint.json")).unwrap();
        for (what, changed) in [
            (
                "bundle",
                text.replace("layer-4-attention", "layer-5-attention"),
            ),
            (
                "model",
                text.replace("OLMoE-1B-7B-0924", "OLMoE-1B-7B-0925"),
            ),
            ("catalog", text.replace(&hex(CATALOG), &hex(b"[]"))),
        ] {
            std::fs::write(dir.join("full-checkpoint.json"), changed).unwrap();
            assert!(load(&dir, 0, PARTS).is_err(), "{what}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn a_directory_without_dense_bundles_serves_no_rows_and_a_bad_shard_is_refused() {
        let dir = std::env::temp_dir().join(format!("mesh-qkv-none-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(load(&dir, 1, PARTS).unwrap().is_empty());
        assert!(load(&dir, 4, PARTS).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
