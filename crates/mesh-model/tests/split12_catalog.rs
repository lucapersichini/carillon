//! The resident layout through the whole expert path (catalog open, verified load, cache, BF16 inference).
//! Its own test binary, so that the process-wide layout switch cannot reach any other test.
#![cfg(feature = "bf16-cpu")]
use mesh_engine::bf16::{Bf16Kernel, ResidentLayout, resident_layout_counts, set_resident_layout};
use mesh_model::{ExpertPolicy, RealCatalog, Result};
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, path::Path, sync::Mutex};

/// The layout switch is process-wide: the tests of this binary take turns.
static LAYOUT: Mutex<()> = Mutex::new(());

/// Two authored BF16 experts of 64 x 128 matrices whose weights use six exponents of either sign, the shape
/// of trained experts for the layout (no escapes).
fn fixture(root: &Path, n: usize, h: usize) -> Result<()> {
    fs::create_dir(root)?;
    let raw = vec![0.001f32; 2 * n]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let router = serialize(
        [("router", TensorView::new(Dtype::F32, vec![2, n], &raw)?)],
        None,
    )?;
    fs::write(root.join("router.safetensors"), &router)?;
    let mut experts = serde_json::Map::new();
    for id in 0..2 {
        let mut seed = 42u64 + id * 17;
        let mut matrix = |count| {
            (0..count)
                .flat_map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let w = (((seed >> 32) & 1) as u16) << 15
                        | ((119 + (seed / 100) % 4) as u16) << 7
                        | ((seed >> 40) & 127) as u16;
                    w.to_le_bytes()
                })
                .collect::<Vec<_>>()
        };
        let a = matrix(n * h);
        let b = matrix(n * h);
        let c = matrix(n * h);
        let bytes = serialize(
            [
                ("gate", TensorView::new(Dtype::BF16, vec![h, n], &a)?),
                ("up", TensorView::new(Dtype::BF16, vec![h, n], &b)?),
                ("down", TensorView::new(Dtype::BF16, vec![n, h], &c)?),
            ],
            None,
        )?;
        fs::write(root.join(format!("expert-{id}.safetensors")), &bytes)?;
        experts.insert(
            id.to_string(),
            json!({"sha256":format!("{:x}",Sha256::digest(&bytes)),"names":["gate","up","down"]}),
        );
    }
    let manifest = json!({"format":"mesh-gated-catalog-v1","model":"authored-split12-catalog","revision":"1","normalization":"full-softmax","input_size":n,"hidden_size":h,"total_experts":2,"top_k":2,"router":{"sha256":format!("{:x}",Sha256::digest(&router)),"names":["router"]},"experts":experts});
    fs::write(
        root.join("catalog.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}

#[test]
fn a_catalog_serves_bit_identical_experts_from_the_split_layout() -> Result<()> {
    let _turn = LAYOUT
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
        return Ok(());
    }
    let (n, h) = (128, 64);
    let root = std::env::temp_dir().join(format!("mesh-split12-catalog-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fixture(&root, n, h)?;
    let xs: Vec<Vec<f32>> = (0..3)
        .map(|v| {
            (0..n)
                .map(|j| 0.5 * (((j * 17 + v * 13 + 3) % 101) as f32 / 101. - 0.5))
                .collect()
        })
        .collect();
    let budget = 2 * n * h * 12;
    let run = |layout: ResidentLayout| -> Result<(Vec<Vec<u32>>, usize)> {
        set_resident_layout(layout);
        let mut catalog = RealCatalog::open(&root, 64 * 1024 * 1024, budget)?;
        let out = xs
            .iter()
            .map(|x| {
                Ok(catalog
                    .infer_bf16(x, Bf16Kernel::Auto)?
                    .iter()
                    .map(|v| v.to_bits())
                    .collect())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((out, catalog.metrics().resident_bytes))
    };
    // The counters are process-wide: compare them across the runs.
    let (start, _, saved_before) = resident_layout_counts();
    let (plain, plain_bytes) = run(ResidentLayout::Plain)?;
    let (after_plain, _, _) = resident_layout_counts();
    assert_eq!(after_plain, start, "plain run kept a split matrix");
    let (split, split_bytes) = run(ResidentLayout::Split12)?;
    let (matrices, _, saved) = resident_layout_counts();
    assert!(
        matrices >= start + 6,
        "the experts did not use the split layout: {matrices}"
    );
    assert!(saved > saved_before);
    assert_eq!(plain, split);
    // Both experts, three matrices of 2 bytes per weight: the cache accounts the plain words at that size and the
    // split layout at what it really occupies (about three quarters).
    assert_eq!(plain_bytes, 12 * n * h);
    assert!(split_bytes * 100 <= plain_bytes * 80, "{split_bytes}");
    set_resident_layout(ResidentLayout::Split12);
    fs::remove_dir_all(&root)?;
    Ok(())
}

#[test]
fn a_budget_below_the_logical_size_admits_the_shard_that_the_split_layout_makes_fit() -> Result<()>
{
    let _turn = LAYOUT
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
        return Ok(());
    }
    let (n, h) = (128, 64);
    let root = std::env::temp_dir().join(format!("mesh-split12-capacity-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fixture(&root, n, h)?;
    // Two experts of 3 * 128 * 64 * 2 = 49,152 bytes of plain words; the budget holds one and a half of them.
    let logical = 2 * 3 * n * h * 2;
    let budget = 90_000;
    assert!(budget < logical);
    set_resident_layout(ResidentLayout::Plain);
    let mut plain = RealCatalog::open(&root, 64 * 1024 * 1024, budget)?;
    assert!(
        plain
            .preload_resident(&[0, 1], ExpertPolicy::OriginalBf16(Bf16Kernel::Auto))
            .is_err()
    );
    set_resident_layout(ResidentLayout::Split12);
    let mut split = RealCatalog::open(&root, 64 * 1024 * 1024, budget)?;
    let report = split.preload_resident(&[0, 1], ExpertPolicy::OriginalBf16(Bf16Kernel::Auto))?;
    assert_eq!(report.payload_bytes, logical);
    assert!(
        report.resident_bytes * 100 <= logical * 80,
        "{}",
        report.resident_bytes
    );
    assert!(report.resident_bytes <= budget);
    let metrics = split.metrics();
    assert_eq!(
        (metrics.evictions, metrics.resident_bytes),
        (0, report.resident_bytes)
    );
    // Serving from the sealed shard never evicts or reloads, and gives the plain answer.
    let x: Vec<f32> = (0..n)
        .map(|j| 0.25 * (((j * 7 + 3) % 31) as f32 / 31. - 0.5))
        .collect();
    let got = split.infer_bf16(&x, Bf16Kernel::Auto)?;
    set_resident_layout(ResidentLayout::Plain);
    let mut roomy = RealCatalog::open(&root, 64 * 1024 * 1024, 2 * logical)?;
    let want = roomy.infer_bf16(&x, Bf16Kernel::Auto)?;
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(split.metrics().evictions, 0);
    set_resident_layout(ResidentLayout::Split12);
    fs::remove_dir_all(&root)?;
    Ok(())
}

#[test]
fn a_sealed_shard_is_read_by_many_threads_at_once_and_gives_the_answers_of_the_catalog()
-> Result<()> {
    let _turn = LAYOUT
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
        return Ok(());
    }
    let (n, h) = (128, 64);
    let root = std::env::temp_dir().join(format!("mesh-split12-sealed-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fixture(&root, n, h)?;
    set_resident_layout(ResidentLayout::Split12);
    let mut catalog = RealCatalog::open(&root, 64 * 1024 * 1024, 1 << 20)?;
    // No view before the shard is sealed.
    assert!(catalog.resident_experts().is_none());
    catalog.preload_resident(&[0, 1], ExpertPolicy::OriginalBf16(Bf16Kernel::Auto))?;
    let view = catalog.resident_experts().expect("a sealed BF16 shard");
    assert_eq!((view.input_size(), view.expert_ids()), (n, vec![0, 1]));
    let rows = |tokens: usize, salt: usize| -> Vec<f32> {
        (0..tokens * n)
            .map(|j| 0.5 * (((j * 17 + salt * 13 + 3) % 101) as f32 / 101. - 0.5))
            .collect()
    };
    // What the catalog itself gives, for one and several tokens of each expert.
    let mut want = Vec::new();
    for id in 0..2 {
        for tokens in [1usize, 2, 5] {
            let input = rows(tokens, id + tokens);
            let bits: Vec<u32> = catalog
                .execute_bf16_tokens(id, &input, tokens, Bf16Kernel::Auto)?
                .iter()
                .map(|v| v.to_bits())
                .collect();
            want.push((id, tokens, input, bits));
        }
    }
    let before = catalog.metrics();
    // Eight threads at once, each through every case several times, with no lock and no load.
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    for _ in 0..20 {
                        for (id, tokens, input, bits) in &want {
                            let got: Vec<u32> = view
                                .execute_tokens(*id, input, *tokens)?
                                .iter()
                                .map(|v| v.to_bits())
                                .collect();
                            assert_eq!(&got, bits, "expert {id} tokens {tokens}");
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        for job in jobs {
            job.join()
                .expect("thread panicked")
                .expect("execution failed");
        }
    });
    let after = catalog.metrics();
    assert_eq!(
        (
            after.load_attempts,
            after.misses,
            after.evictions,
            after.resident_bytes
        ),
        (
            before.load_attempts,
            before.misses,
            before.evictions,
            before.resident_bytes
        )
    );
    // The view refuses what the sealed shard does not hold and what is not a valid input.
    assert!(view.execute_tokens(2, &rows(1, 0), 1).is_err());
    assert!(view.execute_tokens(0, &rows(1, 0), 0).is_err());
    assert!(view.execute_tokens(0, &rows(1, 0)[..n - 1], 1).is_err());
    assert!(view.execute_tokens(0, &rows(2, 0), 1).is_err());
    let mut nan = rows(1, 0);
    nan[3] = f32::NAN;
    assert!(view.execute_tokens(0, &nan, 1).is_err());
    fs::remove_dir_all(&root)?;
    Ok(())
}
