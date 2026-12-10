//! The low-bit copy of an expert as the file a node is given (ADR 0097, ninth test): the codes and scales of the three matrices in a safetensors file, authenticated
//! like any other expert by the digest its catalog lists, in place of the BF16 weights the copy would otherwise be built from at start.
use crate::{Checkpoint, Result};
use mesh_engine::bf16::select::{LowBitExpert, LowBitPartOwned, LowBitSetting};
use safetensors::{
    Dtype, SafeTensors,
    tensor::{TensorView, serialize},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;

/// What a catalog of copies says about its experts (`expert_copy.format`).
pub const COPY_FORMAT: &str = "mesh-lowbit-v1";
/// The names of the three matrices of an expert: each is stored as `<name>.codes` and `<name>.scales`.
const NAMES: [&str; 3] = ["gate", "up", "down"];

impl Checkpoint {
    /// The low-bit expert a file of copies keeps. `input` is the width of the expert's input and `hidden` the width between its matrices; the shapes and the
    /// bits of the three matrices come from the setting and these widths, and every array is checked against them. Budget covers the arrays.
    pub fn lowbit_expert(
        &self,
        setting: LowBitSetting,
        input: usize,
        hidden: usize,
        payload_limit: usize,
    ) -> Result<LowBitExpert> {
        let tensors = SafeTensors::deserialize(&self.bytes)?;
        if tensors.len() != 6 {
            return Err("a low-bit expert file holds six arrays".into());
        }
        let want = [
            (setting.gate_up, hidden, input),
            (setting.gate_up, hidden, input),
            (setting.down, input, hidden),
        ];
        let words = |name: String, rows: usize| -> Result<Vec<u16>> {
            let view = tensors.tensor(&name)?;
            if view.dtype() != Dtype::U16
                || view.shape().len() != 2
                || view.shape()[0] != rows
                || view.shape()[1] == 0
            {
                return Err(
                    "a low-bit array is a nonempty rank-two U16 with the rows of its matrix".into(),
                );
            }
            Ok(view
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect())
        };
        let mut total = 0usize;
        let mut parts = Vec::with_capacity(3);
        for (name, (bits, rows, cols)) in NAMES.into_iter().zip(want) {
            let codes = words(format!("{name}.codes"), rows)?;
            let scales = words(format!("{name}.scales"), rows)?;
            total = total
                .checked_add(2 * (codes.len() + scales.len()))
                .ok_or("low-bit payload overflow")?;
            if total > payload_limit {
                return Err("low-bit payload limit exceeded".into());
            }
            parts.push(LowBitPartOwned {
                bits,
                rows,
                cols,
                codes,
                scales,
            });
        }
        let parts: [LowBitPartOwned; 3] = parts.try_into().map_err(|_| "three matrices")?;
        Ok(LowBitExpert::from_parts(setting, input, hidden, parts)?)
    }
}

/// The file that keeps an expert's copy: `<name>.codes` and `<name>.scales` for gate, up and down, as little-endian U16 arrays of `rows` rows.
pub fn lowbit_expert_file(expert: &LowBitExpert) -> Result<Vec<u8>> {
    let parts = expert.to_parts();
    let mut names = Vec::new();
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    let mut shapes = Vec::new();
    for (name, part) in NAMES.into_iter().zip(&parts) {
        for (suffix, words) in [("codes", part.codes), ("scales", part.scales)] {
            names.push(format!("{name}.{suffix}"));
            buffers.push(words.iter().flat_map(|w| w.to_le_bytes()).collect());
            shapes.push(vec![part.rows, words.len() / part.rows]);
        }
    }
    let views = names
        .iter()
        .zip(&buffers)
        .zip(shapes)
        .map(|((name, data), shape)| Ok((name.as_str(), TensorView::new(Dtype::U16, shape, data)?)))
        .collect::<Result<Vec<_>>>()?;
    Ok(serialize(views, None)?)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(text: &str) -> Result<[u8; 32]> {
    if text.len() != 64 || !text.is_ascii() {
        return Err("invalid SHA256".into());
    }
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16)?;
    }
    Ok(out)
}

/// What `convert_catalog` did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conversion {
    pub experts: usize,
    /// Bytes of the expert files before and after.
    pub bytes_before: u64,
    pub bytes_after: u64,
}

/// Turns the catalog of original BF16 experts in `root` into a catalog of their copies, in place: every expert file `expert-<id>.safetensors` is
/// authenticated against its digest, its copy at `setting` is built from the BF16 words, and the file is replaced (written aside and renamed) by the
/// file of the copy; `catalog.json` is rewritten with the new digests, `"expert_dtype": "lowbit"` and `"expert_copy"`. Nothing but the expert files
/// and the catalog changes. An expert that fails leaves its file and the catalog as they were; one catalog of copies is not converted again.
pub fn convert_catalog(
    root: &Path,
    setting: LowBitSetting,
    source_limit: usize,
) -> Result<Conversion> {
    let path = root.join("catalog.json");
    let bytes = std::fs::read(&path)?;
    if bytes.len() > 1024 * 1024 {
        return Err("catalog byte limit exceeded".into());
    }
    let mut catalog: Value = serde_json::from_slice(&bytes)?;
    if catalog["format"] != "mesh-gated-catalog-v1" || catalog["expert_dtype"] != "bf16" {
        return Err("only a catalog of original BF16 experts is converted".into());
    }
    if !setting_ok(setting) {
        return Err("the bits of a low-bit expert are 2 to 5".into());
    }
    let size = |key: &str| -> Result<usize> {
        Ok(usize::try_from(
            catalog[key].as_u64().ok_or("missing shape")?,
        )?)
    };
    let (input, hidden) = (size("input_size")?, size("hidden_size")?);
    let logical = input
        .checked_mul(hidden)
        .and_then(|n| n.checked_mul(6))
        .ok_or("expert size overflow")?;
    let ids: Vec<String> = catalog["experts"]
        .as_object()
        .ok_or("missing experts")?
        .keys()
        .cloned()
        .collect();
    let mut changes = Vec::with_capacity(ids.len());
    let mut conversion = Conversion {
        experts: 0,
        bytes_before: 0,
        bytes_after: 0,
    };
    let mut scratch = Vec::new();
    for name in &ids {
        let id: usize = name.parse()?;
        let entry = &catalog["experts"][name];
        let digest = unhex(entry["sha256"].as_str().ok_or("missing digest")?)?;
        let matrices: Vec<&str> = entry["names"]
            .as_array()
            .ok_or("missing matrix names")?
            .iter()
            .map(|v| v.as_str().ok_or("invalid matrix name"))
            .collect::<std::result::Result<_, _>>()?;
        let file = root.join(format!("expert-{id}.safetensors"));
        let checkpoint =
            Checkpoint::open_profiled_reusing(&file, digest, source_limit, &mut scratch, None)?;
        conversion.bytes_before += checkpoint.source_bytes() as u64;
        let mut tensors = checkpoint.bf16_matrices(&matrices, logical)?;
        checkpoint.recycle_source(&mut scratch);
        let down = tensors.pop().ok_or("missing BF16 down")?;
        let up = tensors.pop().ok_or("missing BF16 up")?;
        let gate = tensors.pop().ok_or("missing BF16 gate")?;
        if gate.rows() != hidden
            || gate.cols() != input
            || up.rows() != hidden
            || up.cols() != input
            || down.rows() != input
            || down.cols() != hidden
        {
            return Err("BF16 expert shape mismatch".into());
        }
        let copy = LowBitExpert::from_tensors(setting, &gate, &up, &down)?;
        let data = lowbit_expert_file(&copy)?;
        let sha = hex(&Sha256::digest(&data));
        let aside = root.join(format!("expert-{id}.safetensors.lowbit"));
        std::fs::write(&aside, &data)?;
        conversion.bytes_after += data.len() as u64;
        conversion.experts += 1;
        changes.push((name.clone(), aside, file, sha));
    }
    // Every copy is written and checked in memory; now the files replace the BF16 ones and the catalog says so.
    for (name, aside, file, sha) in &changes {
        std::fs::rename(aside, file)?;
        catalog["experts"][name] = json!({"sha256": sha, "names": NAMES});
    }
    catalog["expert_dtype"] = json!("lowbit");
    catalog["expert_copy"] = json!({"format": COPY_FORMAT, "setting": setting.text()});
    let rewritten = serde_json::to_vec(&catalog)?;
    // The manifest of a converted checkpoint binds the catalog by its digest (`catalog_sha256`): it says the new one.
    let manifest_path = root.join("full-checkpoint.json");
    if manifest_path.exists() {
        let mut manifest: Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
        manifest["catalog_sha256"] = json!(hex(&Sha256::digest(&rewritten)));
        let aside = root.join("full-checkpoint.json.lowbit");
        std::fs::write(&aside, serde_json::to_vec_pretty(&manifest)?)?;
        std::fs::rename(&aside, &manifest_path)?;
    }
    let tmp = root.join("catalog.json.lowbit");
    std::fs::write(&tmp, &rewritten)?;
    std::fs::rename(&tmp, &path)?;
    Ok(conversion)
}

fn setting_ok(setting: LowBitSetting) -> bool {
    (2..=5).contains(&setting.gate_up) && (2..=5).contains(&setting.down)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_engine::bf16::select::{
        LowBitSetting, clear_lowbit_for_this_thread, set_lowbit_only_for_this_thread,
        set_lowbit_setting_for_this_thread,
    };
    use mesh_engine::bf16::{Bf16GatedExpert, Bf16Kernel, Bf16Tensor};
    use safetensors::tensor::{TensorView as View, serialize as ser};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);
    const WIDTH: usize = 256;

    /// Small deterministic BF16 words (a sum of two odd multiples keeps them varied, finite and of several magnitudes).
    fn words(seed: u64, n: usize) -> Vec<u16> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let v = ((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as f32 * 0.1;
                (v.to_bits() >> 16) as u16
            })
            .collect()
    }
    fn bytes(w: &[u16]) -> Vec<u8> {
        w.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    /// A catalog of two original BF16 experts of width `WIDTH` (an input of `WIDTH`, a hidden size of `WIDTH`) and a router, in a fresh directory.
    fn catalog() -> (std::path::PathBuf, Vec<[Vec<u16>; 3]>) {
        let root = std::env::temp_dir().join(format!(
            "mesh-lowbit-ship-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).unwrap();
        let router = [0f32; 2 * WIDTH]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>();
        let router_file = ser(
            [(
                "router",
                View::new(Dtype::F32, vec![2, WIDTH], &router).unwrap(),
            )],
            None,
        )
        .unwrap();
        std::fs::write(root.join("router.safetensors"), &router_file).unwrap();
        let mut experts = serde_json::Map::new();
        let mut all = Vec::new();
        for id in 0..2u64 {
            let g = words(10 + id, WIDTH * WIDTH);
            let u = words(20 + id, WIDTH * WIDTH);
            let d = words(30 + id, WIDTH * WIDTH);
            let (gb, ub, db) = (bytes(&g), bytes(&u), bytes(&d));
            let file = ser(
                [
                    (
                        "gate",
                        View::new(Dtype::BF16, vec![WIDTH, WIDTH], &gb).unwrap(),
                    ),
                    (
                        "up",
                        View::new(Dtype::BF16, vec![WIDTH, WIDTH], &ub).unwrap(),
                    ),
                    (
                        "down",
                        View::new(Dtype::BF16, vec![WIDTH, WIDTH], &db).unwrap(),
                    ),
                ],
                None,
            )
            .unwrap();
            std::fs::write(root.join(format!("expert-{id}.safetensors")), &file).unwrap();
            experts.insert(
                id.to_string(),
                json!({"sha256": hex(&Sha256::digest(&file)), "names": NAMES}),
            );
            all.push([g, u, d]);
        }
        let manifest = json!({"format": "mesh-gated-catalog-v1", "model": "authored-test", "revision": "1", "normalization": "full-softmax",
            "input_size": WIDTH, "hidden_size": WIDTH, "total_experts": 2, "top_k": 2, "expert_dtype": "bf16",
            "router": {"sha256": hex(&Sha256::digest(&router_file)), "names": ["router"]}, "experts": experts});
        let catalog_bytes = serde_json::to_vec(&manifest).unwrap();
        std::fs::write(root.join("catalog.json"), &catalog_bytes).unwrap();
        let full = json!({"schema": "mesh-olmoe-full-v1", "layers": [], "catalog_sha256": hex(&Sha256::digest(&catalog_bytes))});
        std::fs::write(
            root.join("full-checkpoint.json"),
            serde_json::to_vec_pretty(&full).unwrap(),
        )
        .unwrap();
        (root, all)
    }

    #[test]
    fn a_catalog_of_copies_runs_the_bits_of_the_copies_built_from_the_same_words_in_less_memory() {
        use crate::{ExpertPolicy, RealCatalog};
        let (root, words_of) = catalog();
        let setting = LowBitSetting::parse("4/5").unwrap();
        let report = convert_catalog(&root, setting, 1 << 20).unwrap();
        assert_eq!(report.experts, 2);
        assert!(report.bytes_after * 2 < report.bytes_before, "{report:?}");
        // The manifest of the converted checkpoint binds the new catalog, and keeps the rest.
        let full: Value =
            serde_json::from_slice(&std::fs::read(root.join("full-checkpoint.json")).unwrap())
                .unwrap();
        assert_eq!(
            full["catalog_sha256"],
            json!(hex(&Sha256::digest(
                std::fs::read(root.join("catalog.json")).unwrap()
            )))
        );
        assert_eq!(full["schema"], "mesh-olmoe-full-v1");
        // It cannot be converted twice, and it says what it is.
        assert!(convert_catalog(&root, setting, 1 << 20).is_err());
        let mut catalog = RealCatalog::open(&root, 1 << 20, 1 << 20).unwrap();
        assert_eq!(catalog.expert_copy(), Some(setting));
        assert!(catalog.original_bf16_declared());
        // Reference: the same words, the copy built the usual way, as the only form.
        set_lowbit_setting_for_this_thread(Some(setting));
        set_lowbit_only_for_this_thread(true);
        let built: Vec<Bf16GatedExpert> = words_of
            .iter()
            .map(|[g, u, d]| {
                let t =
                    |w: &Vec<u16>| Bf16Tensor::new(WIDTH, WIDTH, w.clone(), usize::MAX).unwrap();
                Bf16GatedExpert::new(t(g), t(u), t(d), usize::MAX).unwrap()
            })
            .collect();
        clear_lowbit_for_this_thread();
        let x: Vec<f32> = (0..WIDTH).map(|i| (i as f32 * 0.37).sin()).collect();
        let raw = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for (id, expert) in built.iter().enumerate() {
            let want = expert
                .execute_threads(&x, usize::MAX, Bf16Kernel::Portable, 1)
                .unwrap();
            let got = catalog.execute_bf16(id, &x, Bf16Kernel::Portable).unwrap();
            assert_eq!(raw(&got), raw(&want), "expert {id}");
        }
        // Resident service works on the copies, and holds fewer bytes than the logical BF16 payload.
        let mut sealed = RealCatalog::open(&root, 1 << 20, 1 << 20).unwrap();
        let sealed_report = sealed
            .preload_resident(&[0, 1], ExpertPolicy::OriginalBf16(Bf16Kernel::Portable))
            .unwrap();
        assert_eq!(sealed_report.payload_bytes, 2 * WIDTH * WIDTH * 6);
        assert!(sealed_report.resident_bytes * 2 < sealed_report.payload_bytes);
        let handles = sealed.resident_experts().unwrap();
        assert_eq!(
            raw(&handles.execute_tokens(1, &x, 1).unwrap()),
            raw(&built[1]
                .execute_threads(&x, usize::MAX, Bf16Kernel::Portable, 1)
                .unwrap())
        );
        // The F32 path refuses a catalog of copies, and a damaged file is refused by its digest.
        assert!(catalog.execute(0, &x).is_err());
        let file = root.join("expert-1.safetensors");
        let mut data = std::fs::read(&file).unwrap();
        let last = data.len() - 1;
        data[last] ^= 1;
        std::fs::write(&file, &data).unwrap();
        let mut damaged = RealCatalog::open(&root, 1 << 20, 1 << 20).unwrap();
        assert!(damaged.execute_bf16(1, &x, Bf16Kernel::Portable).is_err());
        assert!(damaged.execute_bf16(0, &x, Bf16Kernel::Portable).is_ok());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_catalog_that_is_not_original_bf16_is_not_converted_and_a_failure_changes_nothing() {
        let (root, _) = catalog();
        let setting = LowBitSetting::parse("4/5").unwrap();
        // One expert damaged: nothing is replaced and the catalog is unchanged.
        let before = std::fs::read(root.join("catalog.json")).unwrap();
        let file = root.join("expert-1.safetensors");
        let mut data = std::fs::read(&file).unwrap();
        let last = data.len() - 1;
        data[last] ^= 1;
        std::fs::write(&file, &data).unwrap();
        assert!(convert_catalog(&root, setting, 1 << 20).is_err());
        assert_eq!(std::fs::read(root.join("catalog.json")).unwrap(), before);
        data[last] ^= 1;
        std::fs::write(&file, &data).unwrap();
        // A catalog that is not of original BF16 experts is refused.
        let mut manifest: Value = serde_json::from_slice(&before).unwrap();
        manifest["expert_dtype"] = json!("f32");
        std::fs::write(
            root.join("catalog.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        assert!(convert_catalog(&root, setting, 1 << 20).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_file_of_copies_with_the_wrong_arrays_is_refused() {
        use sha2::Digest as _;
        let (root, words_of) = catalog();
        let setting = LowBitSetting::parse("4/5").unwrap();
        let t = |w: &Vec<u16>| Bf16Tensor::new(WIDTH, WIDTH, w.clone(), usize::MAX).unwrap();
        let [g, u, d] = &words_of[0];
        let copy = LowBitExpert::from_tensors(setting, &t(g), &t(u), &t(d)).unwrap();
        let file = lowbit_expert_file(&copy).unwrap();
        let open =
            |data: Vec<u8>| Checkpoint::from_bytes(data.clone(), Sha256::digest(&data).into());
        let good = open(file.clone()).unwrap();
        assert!(good.lowbit_expert(setting, WIDTH, WIDTH, 1 << 20).is_ok());
        // Another setting, other widths, a budget that is too small.
        assert!(
            good.lowbit_expert(LowBitSetting::parse("4/4").unwrap(), WIDTH, WIDTH, 1 << 20)
                .is_err()
        );
        assert!(
            good.lowbit_expert(setting, WIDTH + 32, WIDTH, 1 << 20)
                .is_err()
        );
        assert!(good.lowbit_expert(setting, WIDTH, WIDTH, 100).is_err());
        // A file with five arrays.
        let tensors = SafeTensors::deserialize(&file).unwrap();
        let five: Vec<(String, TensorView)> = tensors
            .tensors()
            .into_iter()
            .filter(|(n, _)| n != "down.scales")
            .collect();
        let short = serialize(five, None).unwrap();
        assert!(
            open(short)
                .unwrap()
                .lowbit_expert(setting, WIDTH, WIDTH, 1 << 20)
                .is_err()
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
