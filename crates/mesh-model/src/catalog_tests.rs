use super::*;
use safetensors::tensor::{TensorView, serialize};
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};
struct Fixture {
    root: PathBuf,
    manifest: Value,
}
#[test]
fn resident_preflight_rejects_bad_inventory_and_insufficient_budget_before_io() {
    use crate::ExpertPolicy;
    let f = Fixture::new();
    for ids in [vec![], vec![1, 0], vec![0, 0], vec![0, 9], vec![0, 1]] {
        let mut c = RealCatalog::open(&f.root, 4096, 12).unwrap();
        c.set_profiling(true);
        assert!(
            c.preload_resident(&ids, ExpertPolicy::F32(GatedKernel::Reference))
                .is_err()
        );
        assert_eq!(c.metrics().load_attempts, 0);
        assert_eq!(c.profile().unwrap().load.source_read.calls, 0);
        assert!(c.resident_report().is_none());
    }
}
#[test]
fn complete_resident_shard_never_reloads_and_rejects_policy_or_inventory_changes() {
    use crate::ExpertPolicy;
    let f = Fixture::new();
    let mut c = f.open();
    c.set_profiling(true);
    let policy = ExpertPolicy::F32(GatedKernel::Reference);
    let report = c.preload_resident(&[0, 1], policy).unwrap();
    assert_eq!(report.payload_bytes, 24);
    assert_eq!(report.expert_ids, [0, 1]);
    let before = c.metrics();
    let loads = c.profile().unwrap().load;
    for id in 0..2 {
        std::fs::remove_file(f.root.join(format!("expert-{id}.safetensors"))).unwrap();
    }
    for input in [1., -1., 0., 0.125] {
        for id in 0..2 {
            assert!(c.execute_policy(id, &[input], policy).unwrap()[0].is_finite());
        }
    }
    assert!(c.execute_policy(9, &[1.], policy).is_err());
    assert!(
        c.execute_with_kernel(0, &[1.], GatedKernel::MatrixMultiply)
            .is_err()
    );
    assert!(c.preload_resident(&[0], policy).is_err());
    assert_eq!(c.metrics().load_attempts, before.load_attempts);
    assert_eq!(c.metrics().misses, before.misses);
    assert_eq!(c.metrics().evictions, 0);
    assert_eq!(c.profile().unwrap().load, loads);
}
#[test]
fn source_allocation_reuses_storage_but_not_authentication_across_evictions() {
    let f = Fixture::new();
    let mut c = RealCatalog::open(&f.root, 4096, 12).unwrap();
    c.set_profiling(true);
    let gold = c.execute(0, &[1.]).unwrap();
    let allocation = c.source_scratch.as_ref().unwrap().as_ptr();
    assert!(c.source_buffer_capacity() > 0);
    c.execute(1, &[1.]).unwrap();
    assert_eq!(c.source_scratch.as_ref().unwrap().as_ptr(), allocation);
    assert_eq!(c.execute(0, &[1.]).unwrap(), gold);
    assert_eq!(c.profile().unwrap().load.sha256.calls, 3);
    let path = f.root.join("expert-0.safetensors");
    std::fs::write(path, b"corrupt").unwrap();
    c.execute(1, &[1.]).unwrap();
    assert!(
        c.execute(0, &[1.])
            .unwrap_err()
            .to_string()
            .contains("SHA256")
    );
    assert_eq!(c.profile().unwrap().load.sha256.failures, 1);
    assert_eq!(c.metrics().load_failures, 1);
    c.set_source_buffer_reuse(false);
    assert_eq!(c.source_buffer_capacity(), 0);
    c.execute(1, &[1.]).unwrap();
    assert_eq!(c.source_buffer_capacity(), 0);
}
#[cfg(feature = "bf16-cpu")]
mod bf16_cache_tests {
    use super::*;
    use mesh_engine::bf16::{Bf16GatedExpert, Bf16Kernel, Bf16Tensor};
    #[test]
    fn bf16_residency_retains_original_words_and_failed_warmup_never_seals() {
        use crate::ExpertPolicy;
        let f = fixture();
        let policy = ExpertPolicy::OriginalBf16(Bf16Kernel::Portable);
        let mut c = RealCatalog::open(&f.root, 4096, 12).unwrap();
        c.set_profiling(true);
        let report = c.preload_resident(&[0, 1], policy).unwrap();
        assert_eq!(report.payload_bytes, 12);
        let before = c.metrics();
        let profile = c.profile().unwrap().load;
        std::fs::write(f.root.join("expert-1.safetensors"), b"corrupt").unwrap();
        assert!(c.execute_policy(1, &[1.], policy).unwrap()[0].is_finite());
        assert_eq!(c.metrics().misses, before.misses);
        assert_eq!(c.profile().unwrap().load, profile);
        assert!(c.execute(1, &[1.]).is_err());
        let mut failed = RealCatalog::open(&f.root, 4096, 12).unwrap();
        assert!(failed.preload_resident(&[0, 1], policy).is_err());
        assert!(failed.resident_report().is_none());
        assert_eq!(failed.metrics().load_failures, 1);
        assert_eq!(failed.metrics().resident_bytes, 6);
    }
    #[test]
    fn provider_default_policy_mapping_and_preflight_are_explicit() {
        use crate::{CatalogProvider, ExpertPolicy, SelectedExpertBackend};
        let f = fixture();
        let c = RealCatalog::open(&f.root, 4096, 24).unwrap();
        let mut p = CatalogProvider::new(c, 2, 8).unwrap();
        assert!(matches!(
            p.selected_backend(),
            SelectedExpertBackend::F32(_)
        ));
        let before = p.metrics();
        for (layer, ids, x) in [
            (0, vec![], vec![1.]),
            (0, vec![1, 0], vec![1.]),
            (1, vec![0], vec![1.]),
            (usize::MAX, vec![0], vec![1.]),
            (0, vec![0], vec![f32::NAN]),
        ] {
            assert!(p.execute_group(layer, &ids, &x).is_err());
        }
        assert_eq!(p.metrics(), before);
        assert!(p.validate_model(2, 1).is_err());
        assert!(p.validate_model(1, 1).is_ok());
        p.set_policy(ExpertPolicy::OriginalBf16(Bf16Kernel::Portable));
        assert_eq!(p.execute_group(0, &[0, 1], &[1.]).unwrap().len(), 2);
        let c = RealCatalog::open(&f.root, 4096, 24).unwrap();
        let mut p = CatalogProvider::new(c, 2, 7).unwrap();
        assert!(p.execute_group(0, &[0, 1], &[1.]).is_err());
        assert_eq!(p.metrics().load_attempts, 0);
    }
    #[test]
    fn declared_dtype_and_size_bound_automatic_bf16_selection() {
        use crate::{CatalogProvider, SelectedExpertBackend};
        let mut f = fixture();
        f.manifest["expert_dtype"] = json!("bf16");
        f.manifest["input_size"] = json!(512);
        f.manifest["hidden_size"] = json!(1024);
        let data = vec![0u8; 2 * 512 * 4];
        let router = serialize(
            [(
                "router",
                TensorView::new(safetensors::Dtype::F32, vec![2, 512], &data).unwrap(),
            )],
            None,
        )
        .unwrap();
        std::fs::write(f.root.join("router.safetensors"), &router).unwrap();
        f.manifest["router"]["sha256"] = json!(format!("{:x}", Sha256::digest(&router)));
        f.save();
        let p = CatalogProvider::new(
            RealCatalog::open(&f.root, 8192, 12 * 512 * 1024).unwrap(),
            2,
            4096,
        )
        .unwrap();
        assert_eq!(
            matches!(p.selected_backend(), SelectedExpertBackend::OriginalBf16(_)),
            Bf16Kernel::Auto.is_accelerated()
        );
        assert_eq!(p.metrics().load_attempts, 0);
        f.manifest["expert_dtype"] = json!("f32");
        f.save();
        let p = CatalogProvider::new(
            RealCatalog::open(&f.root, 8192, 12 * 512 * 1024).unwrap(),
            2,
            4096,
        )
        .unwrap();
        assert!(matches!(
            p.selected_backend(),
            SelectedExpertBackend::F32(_)
        ));
        f.manifest["expert_dtype"] = json!("bf17");
        f.save();
        assert!(RealCatalog::open(&f.root, 8192, 12 * 512 * 1024).is_err());
    }
    fn fixture() -> Fixture {
        let mut f = Fixture::new();
        let data = serialize(
            ["gate", "up", "down"].into_iter().map(|n| {
                (
                    n,
                    TensorView::new(safetensors::Dtype::BF16, vec![1, 1], &[0x80, 0x3f]).unwrap(),
                )
            }),
            None,
        )
        .unwrap();
        for id in 0..2 {
            std::fs::write(f.root.join(format!("expert-{id}.safetensors")), &data).unwrap();
            f.manifest["experts"][id.to_string()]["sha256"] =
                json!(format!("{:x}", Sha256::digest(&data)));
        }
        f.save();
        f
    }
    #[test]
    fn representation_keys_are_disjoint_but_kernel_changes_hit() {
        let f = fixture();
        let mut c = RealCatalog::open(&f.root, 4096, 18).unwrap();
        let model = c.model_id();
        let a = c.execute(0, &[1.]).unwrap();
        let b = c.execute_bf16(0, &[1.], Bf16Kernel::Auto).unwrap();
        assert_eq!(a, b);
        assert_eq!(c.metrics().resident_bytes, 18);
        assert_eq!(c.execute_bf16(0, &[1.], Bf16Kernel::Portable).unwrap(), b);
        assert_eq!(c.execute(0, &[1.]).unwrap(), a);
        assert_eq!(
            (c.metrics().hits, c.metrics().misses, c.metrics().evictions),
            (2, 2, 0)
        );
        assert_eq!(c.model_id(), model);
        let names = ["gate", "up", "down"];
        assert_ne!(
            ExpertCacheKey::new(0, [1; 32], &names).unwrap(),
            ExpertCacheKey::original_bf16(0, [1; 32], &names).unwrap()
        );
        assert_ne!(
            ExpertCacheKey::original_bf16(0, [1; 32], &names).unwrap(),
            ExpertCacheKey::original_bf16(0, [2; 32], &names).unwrap()
        );
        assert_ne!(
            ExpertCacheKey::original_bf16(0, [1; 32], &names).unwrap(),
            ExpertCacheKey::original_bf16(0, [1; 32], &["up", "gate", "down"]).unwrap()
        );
    }
    #[test]
    fn equal_budget_retains_two_bf16_experts_and_one_f32_expert() {
        let f = fixture();
        let mut bf = RealCatalog::open(&f.root, 4096, 12).unwrap();
        let mut fp = RealCatalog::open(&f.root, 4096, 12).unwrap();
        for id in [0, 1, 0, 1] {
            assert_eq!(
                bf.execute_bf16(id, &[1.], Bf16Kernel::Auto).unwrap(),
                fp.execute(id, &[1.]).unwrap()
            );
        }
        assert_eq!(
            (
                bf.metrics().hits,
                bf.metrics().misses,
                bf.metrics().evictions
            ),
            (2, 2, 0)
        );
        assert_eq!(
            (
                fp.metrics().hits,
                fp.metrics().misses,
                fp.metrics().evictions
            ),
            (0, 4, 3)
        );
        bf.execute(0, &[1.]).unwrap();
        assert_eq!(
            (bf.metrics().evictions, bf.metrics().resident_bytes),
            (2, 12)
        );
        bf.execute_bf16(0, &[1.], Bf16Kernel::Auto).unwrap();
        assert_eq!(
            (bf.metrics().evictions, bf.metrics().resident_bytes),
            (3, 6)
        );
        assert_eq!(bf.metrics().peak_resident_bytes, 12);
    }
    #[test]
    fn sparse_inference_matches_routes_and_weighted_reference() {
        let f = fixture();
        let mut bf = RealCatalog::open(&f.root, 4096, 12).unwrap();
        let mut fp = RealCatalog::open(&f.root, 4096, 24).unwrap();
        assert_eq!(
            bf.routes(&[1.])
                .unwrap()
                .iter()
                .map(|r| r.expert)
                .collect::<Vec<_>>(),
            vec![1, 0]
        );
        for x in [[1.], [-0.25], [0.], [1.]] {
            let a = bf.infer_bf16(&x, Bf16Kernel::Auto).unwrap();
            let b = fp.infer(&x).unwrap();
            assert_eq!(a, b);
        }
        assert_eq!((bf.metrics().load_attempts, bf.metrics().hits), (2, 6));
    }
    #[test]
    fn admission_precedes_expert_io_and_invalid_calls_do_not_mutate_cache() {
        let f = fixture();
        let mut c = RealCatalog::open(&f.root, 4096, 5).unwrap();
        c.set_profiling(true);
        std::fs::remove_file(f.root.join("expert-0.safetensors")).unwrap();
        assert!(
            c.execute_bf16(0, &[1.], Bf16Kernel::Auto)
                .unwrap_err()
                .to_string()
                .contains("cache payload budget")
        );
        assert_eq!(
            (c.metrics().load_attempts, c.metrics().admission_rejections),
            (0, 1)
        );
        let before = c.metrics();
        let profile = c.profile();
        for (id, x) in [(0, vec![]), (99, vec![1.]), (0, vec![f32::NAN])] {
            assert!(c.execute_bf16(id, &x, Bf16Kernel::Auto).is_err());
        }
        assert_eq!(c.metrics(), before);
        assert_eq!(c.profile(), profile);
        assert_eq!(c.profile().unwrap().load.source_read.calls, 0);
    }
    #[test]
    fn warm_snapshot_survives_disk_corruption_but_reload_is_authenticated() {
        let f = fixture();
        let mut c = RealCatalog::open(&f.root, 4096, 6).unwrap();
        c.set_profiling(true);
        let path = f.root.join("expert-0.safetensors");
        let original = std::fs::read(&path).unwrap();
        let gold = c.execute_bf16(0, &[1.], Bf16Kernel::Auto).unwrap();
        std::fs::write(&path, b"corrupt").unwrap();
        assert_eq!(
            c.execute_bf16(0, &[1.], Bf16Kernel::Portable).unwrap(),
            gold
        );
        c.execute_bf16(1, &[1.], Bf16Kernel::Auto).unwrap();
        assert!(
            c.execute_bf16(0, &[1.], Bf16Kernel::Auto)
                .unwrap_err()
                .to_string()
                .contains("SHA256")
        );
        assert_eq!(
            (c.metrics().resident_bytes, c.metrics().load_failures),
            (0, 1)
        );
        assert_eq!(c.profile().unwrap().load.sha256.failures, 1);
        assert_eq!(c.profile().unwrap().load.decode.calls, 2);
        std::fs::write(&path, original).unwrap();
        assert_eq!(c.execute_bf16(0, &[1.], Bf16Kernel::Auto).unwrap(), gold);
        assert_eq!(c.profile().unwrap().expert_compute.calls, 4);
    }
    #[test]
    fn dtype_and_manifest_shape_failures_leave_no_partial_entry() {
        let f = Fixture::new();
        let mut c = RealCatalog::open(&f.root, 4096, 12).unwrap();
        c.set_profiling(true);
        assert!(
            c.execute_bf16(0, &[1.], Bf16Kernel::Auto)
                .unwrap_err()
                .to_string()
                .contains("original BF16")
        );
        assert_eq!(
            (c.metrics().load_failures, c.metrics().resident_bytes),
            (1, 0)
        );
        assert_eq!(c.profile().unwrap().load.decode.failures, 1);
        c.execute(0, &[1.]).unwrap();
        let mut f = fixture();
        f.manifest["hidden_size"] = json!(2);
        f.save();
        let mut c = RealCatalog::open(&f.root, 4096, 12).unwrap();
        assert!(
            c.execute_bf16(0, &[1.], Bf16Kernel::Auto)
                .unwrap_err()
                .to_string()
                .contains("shape mismatch")
        );
        assert_eq!(c.metrics().resident_bytes, 0);
    }
    #[test]
    fn standalone_typed_cache_checks_actual_payload() {
        let mut cache = crate::Bf16ExpertCache::new(6, 1).unwrap();
        let make = || {
            let t = || Bf16Tensor::new(1, 1, vec![0x3f80], 2).unwrap();
            Ok(Bf16GatedExpert::new(t(), t(), t(), 6).unwrap())
        };
        let k = ExpertCacheKey::original_bf16(0, [1; 32], &["gate", "up", "down"]).unwrap();
        assert!(cache.get_or_load(k, 5, make).is_err());
        assert_eq!(cache.metrics().resident_bytes, 0);
        cache.get_or_load(k, 6, make).unwrap();
        assert_eq!(cache.metrics().resident_bytes, 6);
    }
    #[cfg(feature = "faer-cpu")]
    #[test]
    fn bf16_does_not_create_or_reuse_adaptive_f32_plans() {
        let f = fixture();
        let mut c = RealCatalog::open(&f.root, 4096, 18).unwrap();
        c.set_adaptive(Some(crate::AdaptiveConfig {
            allow_reassociation: true,
            ..Default::default()
        }))
        .unwrap();
        let context = c.adaptive_context();
        let metrics = c.adaptive_metrics();
        c.execute_bf16(0, &[1.], Bf16Kernel::Auto).unwrap();
        assert_eq!(c.adaptive_context(), context);
        assert_eq!(c.adaptive_metrics(), metrics);
        assert!(c.adaptive_decision(0).unwrap().is_none());
        c.execute_adaptive(0, &[1.]).unwrap();
        assert!(c.adaptive_decision(0).unwrap().is_some());
        assert_eq!(c.metrics().resident_bytes, 18);
    }
}

#[test]
fn reuse_census_checks_integrity_without_inference_or_cache_changes() {
    let f = Fixture::new();
    let c = RealCatalog::open(&f.root, 4096, 12).unwrap();
    let before = c.metrics();
    let a = c
        .audit_reuse(0, crate::ReuseAuditLimits::default())
        .unwrap();
    assert_eq!(
        (a.blocks, a.storage_unique_blocks, a.operation_unique_blocks),
        (3, 1, 2)
    );
    assert_eq!((a.coefficients, a.scalar_groups), (3, 3));
    assert_eq!(c.metrics(), before);
    std::fs::write(f.root.join("expert-0.safetensors"), b"corrupted").unwrap();
    assert!(
        c.audit_reuse(0, crate::ReuseAuditLimits::default())
            .unwrap_err()
            .to_string()
            .contains("SHA256")
    );
    assert_eq!(c.metrics(), before);
    assert!(
        c.audit_reuse(999, crate::ReuseAuditLimits::default())
            .is_err()
    );
}

#[test]
fn reuse_census_admission_precedes_source_access_and_accepts_bf16() {
    let mut f = Fixture::new();
    let data = serialize(
        ["gate", "up", "down"].into_iter().map(|name| {
            (
                name,
                TensorView::new(safetensors::Dtype::BF16, vec![1, 1], &[0x80, 0x3f]).unwrap(),
            )
        }),
        None,
    )
    .unwrap();
    std::fs::write(f.root.join("expert-0.safetensors"), &data).unwrap();
    f.manifest["experts"]["0"]["sha256"] = json!(format!("{:x}", Sha256::digest(&data)));
    f.save();
    let c = RealCatalog::open(&f.root, 4096, 0).unwrap();
    assert_eq!(
        c.audit_reuse(0, crate::ReuseAuditLimits::default())
            .unwrap()
            .decoded_bytes,
        12
    );
    std::fs::remove_file(f.root.join("expert-0.safetensors")).unwrap();
    let error = c
        .audit_reuse(
            0,
            crate::ReuseAuditLimits {
                decoded_bytes: 1,
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(error.to_string().contains("resource admission"));
}
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "mesh-real-catalog-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).unwrap();
        let raw = [0_f32.to_le_bytes(), 1_f32.to_le_bytes()].concat();
        let router = serialize(
            [(
                "router",
                TensorView::new(safetensors::Dtype::F32, vec![2, 1], &raw).unwrap(),
            )],
            None,
        )
        .unwrap();
        std::fs::write(root.join("router.safetensors"), &router).unwrap();
        let hash = |b: &[u8]| {
            Sha256::digest(b)
                .iter()
                .map(|n| format!("{n:02x}"))
                .collect::<String>()
        };
        let mut experts = serde_json::Map::new();
        for id in 0..2 {
            let one = 1_f32.to_le_bytes();
            let data = serialize(
                [
                    (
                        "gate",
                        TensorView::new(safetensors::Dtype::F32, vec![1, 1], &one).unwrap(),
                    ),
                    (
                        "up",
                        TensorView::new(safetensors::Dtype::F32, vec![1, 1], &one).unwrap(),
                    ),
                    (
                        "down",
                        TensorView::new(safetensors::Dtype::F32, vec![1, 1], &one).unwrap(),
                    ),
                ],
                None,
            )
            .unwrap();
            std::fs::write(root.join(format!("expert-{id}.safetensors")), &data).unwrap();
            experts.insert(
                id.to_string(),
                json!({"sha256":hash(&data),"names":["gate","up","down"]}),
            );
        }
        let manifest = json!({"format":"mesh-gated-catalog-v1","model":"authored-test","revision":"1","normalization":"full-softmax","input_size":1,"hidden_size":1,"total_experts":2,"top_k":2,"router":{"sha256":hash(&router),"names":["router"]},"experts":experts});
        let f = Self { root, manifest };
        f.save();
        f
    }
    fn save(&self) {
        std::fs::write(
            self.root.join("catalog.json"),
            serde_json::to_vec(&self.manifest).unwrap(),
        )
        .unwrap();
    }
    fn open(&self) -> RealCatalog {
        RealCatalog::open(&self.root, 4096, 24).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        for name in [
            "catalog.json",
            "router.safetensors",
            "expert-0.safetensors",
            "expert-1.safetensors",
        ] {
            let _ = std::fs::remove_file(self.root.join(name));
        }
        let _ = std::fs::remove_dir(&self.root);
    }
}
#[test]
fn the_catalog_declares_whether_the_selected_routes_sum_to_one() {
    // Two experts with the router logits 0 and 1 for the input 1, one of them selected: the whole bank keeps its mass (the weight of
    // the expert is e / (1 + e)); the selected softmax makes it 1 (Qwen3: norm_topk_prob). Any other word is refused.
    let mut f = Fixture::new();
    f.manifest["top_k"] = json!(1);
    f.save();
    let full = f.open().routes(&[1.]).unwrap();
    assert_eq!((full.len(), full[0].expert), (1, 1));
    assert!((f64::from(full[0].weight) - 1_f64.exp() / (1. + 1_f64.exp())).abs() < 1e-6);
    f.manifest["normalization"] = json!("selected-softmax");
    f.save();
    let mut selected = f.open();
    let routes = selected.routes(&[1.]).unwrap();
    assert_eq!((routes[0].expert, routes[0].weight), (1, 1.));
    assert!((selected.infer(&[1.]).unwrap()[0] as f64 - 1. / (1. + (-1_f64).exp())).abs() < 1e-6);
    for word in ["selected", "FULL-SOFTMAX", ""] {
        f.manifest["normalization"] = json!(word);
        f.save();
        assert!(RealCatalog::open(&f.root, 4096, 24).is_err());
    }
    f.manifest["normalization"] = json!(1);
    f.save();
    assert!(RealCatalog::open(&f.root, 4096, 24).is_err());
}
#[test]
fn actual_weights_route_and_infer_without_synthetic_regeneration() {
    let f = Fixture::new();
    let mut c = f.open();
    assert_eq!(c.routes(&[1.]).unwrap()[0].expert, 1);
    let y = c.infer(&[1.]).unwrap()[0];
    assert!((y as f64 - 1. / (1. + (-1_f64).exp())).abs() < 1e-6);
    std::fs::remove_file(f.root.join("expert-1.safetensors")).unwrap();
    let mut partial = f.open();
    assert!(partial.execute(0, &[1.]).is_ok());
    assert!(partial.infer(&[1.]).is_err());
}

#[test]
fn catalog_cache_retains_more_than_64_verified_experts_within_byte_budget() {
    let mut f = Fixture::new();
    let count = 70;
    let raw = vec![0u8; count * 4];
    let router = serialize(
        [(
            "router",
            TensorView::new(safetensors::Dtype::F32, vec![count, 1], &raw).unwrap(),
        )],
        None,
    )
    .unwrap();
    std::fs::write(f.root.join("router.safetensors"), &router).unwrap();
    f.manifest["total_experts"] = json!(count);
    f.manifest["router"]["sha256"] = json!(format!("{:x}", Sha256::digest(&router)));
    let descriptor = f.manifest["experts"]["0"].clone();
    for id in 2..count {
        std::fs::copy(
            f.root.join("expert-0.safetensors"),
            f.root.join(format!("expert-{id}.safetensors")),
        )
        .unwrap();
        f.manifest["experts"][id.to_string()] = descriptor.clone();
    }
    f.save();
    let mut full = RealCatalog::open(&f.root, 4096, count * 12).unwrap();
    assert_eq!(
        full.cache_entry_limit(),
        count * if cfg!(feature = "bf16-cpu") { 2 } else { 1 }
    );
    for _ in 0..2 {
        for id in 0..count {
            assert!(
                (full.execute(id, &[1.]).unwrap()[0] - 1.0 / (1.0 + (-1.0_f32).exp())).abs() < 1e-6
            );
        }
    }
    assert_eq!(full.metrics().load_attempts, count as u64);
    assert_eq!(full.metrics().hits, count as u64);
    assert_eq!(full.metrics().evictions, 0);
    assert_eq!(full.metrics().resident_bytes, count * 12);
    let mut bounded = RealCatalog::open(&f.root, 4096, 35 * 12).unwrap();
    for id in 0..count {
        bounded.execute(id, &[1.]).unwrap();
    }
    assert_eq!(bounded.metrics().peak_resident_bytes, 35 * 12);
    assert_eq!(bounded.metrics().evictions, 35);
    for id in 2..count {
        std::fs::remove_file(f.root.join(format!("expert-{id}.safetensors"))).unwrap();
    }
}
#[test]
fn catalog_content_identity_and_validation_are_explicit() {
    let mut f = Fixture::new();
    let id = f.open().model_id();
    f.manifest["revision"] = json!("2");
    f.save();
    assert_ne!(id, f.open().model_id());
    f.manifest["experts"]["../escape"] = f.manifest["experts"]["0"].clone();
    f.save();
    assert!(RealCatalog::open(&f.root, 4096, 24).is_err());
    f.manifest["experts"]
        .as_object_mut()
        .unwrap()
        .remove("../escape");
    f.manifest["input_size"] = json!(2);
    f.save();
    assert!(RealCatalog::open(&f.root, 4096, 24).is_err());
}
#[test]
fn corrupted_sources_fail_on_load_but_verified_snapshot_remains_immutable() {
    let f = Fixture::new();
    let mut c = f.open();
    let first = c.execute(0, &[1.]).unwrap();
    std::fs::write(f.root.join("expert-0.safetensors"), [0; 8]).unwrap();
    assert_eq!(c.execute(0, &[1.]).unwrap(), first);
    assert!(f.open().execute(0, &[1.]).is_err());
    assert!(c.execute(0, &[f32::NAN]).is_err());
}

#[test]
fn backend_selection_reuses_verified_resident_weights_and_preserves_default() {
    let f = Fixture::new();
    let mut catalog = f.open();
    let identity = catalog.model_id();
    let expected = catalog.execute(0, &[0.3]).unwrap();
    let misses = catalog.metrics().misses;
    // The same admitted immutable cache entry is sufficient after its source disappears.
    std::fs::remove_file(f.root.join("expert-0.safetensors")).unwrap();
    for kernel in [
        GatedKernel::Reference,
        GatedKernel::MatrixMultiply,
        #[cfg(feature = "faer-cpu")]
        GatedKernel::Faer,
    ] {
        let result = catalog.execute_with_kernel(0, &[0.3], kernel).unwrap();
        assert!((expected[0] - result[0]).abs() <= 1e-5 + 2e-4 * expected[0].abs());
        assert_eq!(catalog.metrics().misses, misses);
        assert_eq!(catalog.model_id(), identity);
        assert!(catalog.execute_with_kernel(99, &[0.3], kernel).is_err());
        assert!(catalog.execute_with_kernel(0, &[f32::NAN], kernel).is_err());
    }
    assert_eq!(catalog.execute(0, &[0.3]).unwrap(), expected);
}

#[test]
fn profiling_tracks_misses_hits_and_epochs_without_changing_residency_or_outputs() {
    let f = Fixture::new();
    let mut c = f.open();
    assert_eq!(c.profile(), None);
    c.set_profiling(true);
    let expected = c.execute(0, &[0.3]).unwrap();
    let cold = c.profile().unwrap();
    assert_eq!(cold.cache_access.calls, 1);
    assert_eq!(cold.expert_compute.calls, 1);
    for phase in [
        cold.load.source_read,
        cold.load.sha256,
        cold.load.structure_validation,
        cold.load.decode,
    ] {
        assert_eq!((phase.calls, phase.failures), (1, 0));
    }
    assert!(
        cold.cache_access.wall_ns
            >= cold.load.source_read.wall_ns
                + cold.load.sha256.wall_ns
                + cold.load.structure_validation.wall_ns
                + cold.load.decode.wall_ns
    );
    std::fs::remove_file(f.root.join("expert-0.safetensors")).unwrap();
    assert_eq!(c.execute(0, &[0.3]).unwrap(), expected);
    let warm = c.profile().unwrap();
    assert_eq!(warm.load, cold.load);
    assert_eq!(warm.cache_access.calls, 2);
    assert_eq!(warm.expert_compute.calls, 2);
    let cache = c.metrics();
    c.set_profiling(true);
    assert_eq!(c.profile(), Some(CatalogProfile::default()));
    assert_eq!(c.metrics(), cache);
    assert_eq!(c.execute(0, &[0.3]).unwrap(), expected);
    assert_eq!(c.profile().unwrap().load, ExpertLoadProfile::default());
    c.set_profiling(false);
    assert_eq!(c.execute(0, &[0.3]).unwrap(), expected);
    assert_eq!(c.profile(), None);
}

#[test]
fn profiling_retains_failed_integrity_and_admission_without_decode_or_compute() {
    let f = Fixture::new();
    let mut c = f.open();
    c.set_profiling(true);
    std::fs::write(f.root.join("expert-0.safetensors"), [0; 8]).unwrap();
    assert!(c.execute(0, &[1.]).is_err());
    let p = c.profile().unwrap();
    assert_eq!(p.cache_access.failures, 1);
    assert_eq!((p.load.sha256.calls, p.load.sha256.failures), (1, 1));
    assert_eq!(p.load.structure_validation.calls, 0);
    assert_eq!(p.load.decode.calls, 0);
    assert_eq!(p.expert_compute.calls, 0);
    assert_eq!(c.metrics().resident_bytes, 0);
    let mut small = RealCatalog::open(&f.root, 4096, 1).unwrap();
    small.set_profiling(true);
    assert!(small.execute(1, &[1.]).is_err());
    assert_eq!(small.profile().unwrap().load, ExpertLoadProfile::default());
    assert_eq!(small.profile().unwrap().cache_access.failures, 1);
    assert_eq!(small.metrics().admission_rejections, 1);
}

#[test]
fn profiling_records_missing_source_and_excludes_invalid_requests() {
    let f = Fixture::new();
    let mut c = f.open();
    c.set_profiling(true);
    assert!(c.execute(42, &[1.]).is_err());
    assert!(c.execute(0, &[f32::NAN]).is_err());
    assert_eq!(c.profile(), Some(CatalogProfile::default()));
    std::fs::remove_file(f.root.join("expert-0.safetensors")).unwrap();
    assert!(c.execute(0, &[1.]).is_err());
    let p = c.profile().unwrap();
    assert_eq!(p.load.source_read.failures, 1);
    assert_eq!(p.load.sha256.calls, 0);
    assert_eq!(p.cache_access.failures, 1);
    assert_eq!(c.metrics().load_failures, 1);
}

#[test]
fn profiling_distinguishes_verified_bad_structure_from_bad_decoded_values() {
    for malformed_structure in [true, false] {
        let mut f = Fixture::new();
        let nan = f32::NAN.to_le_bytes();
        let bytes = if malformed_structure {
            vec![0; 8]
        } else {
            serialize(
                [
                    (
                        "gate",
                        TensorView::new(safetensors::Dtype::F32, vec![1, 1], &nan).unwrap(),
                    ),
                    (
                        "up",
                        TensorView::new(safetensors::Dtype::F32, vec![1, 1], &nan).unwrap(),
                    ),
                    (
                        "down",
                        TensorView::new(safetensors::Dtype::F32, vec![1, 1], &nan).unwrap(),
                    ),
                ],
                None,
            )
            .unwrap()
        };
        std::fs::write(f.root.join("expert-0.safetensors"), &bytes).unwrap();
        f.manifest["experts"]["0"]["sha256"] = json!(format!("{:x}", Sha256::digest(&bytes)));
        f.save();
        let mut c = f.open();
        c.set_profiling(true);
        assert!(c.execute(0, &[1.]).is_err());
        let p = c.profile().unwrap();
        assert_eq!(p.load.sha256.failures, 0);
        assert_eq!(
            p.load.structure_validation.failures,
            u64::from(malformed_structure)
        );
        assert_eq!(p.load.decode.calls, u64::from(!malformed_structure));
        assert_eq!(p.load.decode.failures, u64::from(!malformed_structure));
        assert_eq!(p.expert_compute.calls, 0);
        assert_eq!(c.metrics().resident_bytes, 0);
    }
}

#[test]
fn profiling_preserves_numeric_failure_and_all_backend_cache_reuse() {
    let f = Fixture::new();
    let mut c = f.open();
    c.set_profiling(true);
    assert!(c.execute(0, &[f32::MAX]).is_err());
    assert_eq!(c.profile().unwrap().expert_compute.failures, 1);
    let expected = c.execute(0, &[0.3]).unwrap();
    for kernel in [
        GatedKernel::Reference,
        GatedKernel::MatrixMultiply,
        #[cfg(feature = "faer-cpu")]
        GatedKernel::Faer,
    ] {
        let actual = c.execute_with_kernel(0, &[0.3], kernel).unwrap();
        assert!((actual[0] - expected[0]).abs() <= 1e-5 + 2e-4 * expected[0].abs());
    }
    assert_eq!(c.profile().unwrap().load.source_read.calls, 1);
    assert_eq!(c.metrics().misses, 1);
}

#[cfg(feature = "faer-cpu")]
mod adaptive_catalog_tests {
    use super::*;
    use crate::{AdaptiveChoice, AdaptiveConfig};
    fn repeated() -> Fixture {
        let mut f = Fixture::new();
        let save = |path: &Path, shapes: &[(&str, usize, usize)], scale: f32| -> String {
            let bytes: Vec<Vec<u8>> = shapes
                .iter()
                .map(|(_, r, c)| (0..r * c).flat_map(|_| scale.to_le_bytes()).collect())
                .collect();
            let views: Vec<_> = shapes
                .iter()
                .zip(&bytes)
                .map(|((n, r, c), b)| {
                    (
                        *n,
                        TensorView::new(safetensors::Dtype::F32, vec![*r, *c], b).unwrap(),
                    )
                })
                .collect();
            let raw = serialize(views, None).unwrap();
            std::fs::write(path, &raw).unwrap();
            format!("{:x}", Sha256::digest(&raw))
        };
        f.manifest["input_size"] = json!(2);
        f.manifest["hidden_size"] = json!(2);
        f.manifest["router"]["sha256"] = json!(save(
            &f.root.join("router.safetensors"),
            &[("router", 2, 2)],
            0.1
        ));
        for id in 0..2 {
            f.manifest["experts"][id.to_string()]["sha256"] = json!(save(
                &f.root.join(format!("expert-{id}.safetensors")),
                &[("gate", 2, 2), ("up", 2, 2), ("down", 2, 2)],
                0.5 + id as f32 * 0.1
            ));
        }
        f.save();
        f
    }
    fn enable(c: &mut RealCatalog, config: AdaptiveConfig) {
        c.set_adaptive(Some(config)).unwrap();
    }
    fn cse(c: &mut RealCatalog) {
        enable(
            c,
            AdaptiveConfig {
                allow_reassociation: true,
                calibration_ms: 1000,
                ..Default::default()
            },
        );
        // Numerical probes and all budgets remain real. Only timing outcome is
        // simulated in unit tests; the release benchmark has no such override.
        c.adaptive.as_deref_mut().unwrap().test_cse_win = true;
    }
    fn near(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (&a, &b) in a.iter().zip(b) {
            assert!((a - b).abs() <= 1e-5 + 2e-4 * a.abs());
        }
    }
    #[test]
    fn adaptive_is_explicit_and_defaults_do_not_allow_reassociation() {
        let f = repeated();
        let mut c = RealCatalog::open(&f.root, 4096, 48).unwrap();
        assert!(c.execute_adaptive(0, &[0.2, 0.3]).is_err());
        assert_eq!(c.metrics().misses, 0);
        enable(&mut c, AdaptiveConfig::default());
        let actual = c.execute_adaptive(0, &[0.2, 0.3]).unwrap();
        let expected = c
            .execute_with_kernel(0, &[0.2, 0.3], GatedKernel::Faer)
            .unwrap();
        assert_eq!(actual, expected);
        let m = c.adaptive_metrics().unwrap();
        assert_eq!((m.calibrations, m.plan_builds, m.cse_calls), (0, 0, 0));
        assert_eq!(c.adaptive_decision(0).unwrap(), Some(AdaptiveChoice::Faer));
        c.set_adaptive(None).unwrap();
        assert!(c.adaptive_metrics().is_none());
        assert!(c.execute_adaptive(0, &[0., 0.]).is_err());
    }
    #[test]
    fn decisions_and_indices_survive_weight_eviction_without_calibration_or_stale_values() {
        let f = repeated();
        let mut c = RealCatalog::open(&f.root, 4096, 48).unwrap();
        cse(&mut c);
        let first = c.execute_adaptive(0, &[0.2, 0.3]).unwrap();
        c.execute_adaptive(1, &[0.2, 0.3]).unwrap();
        let before = c.adaptive_metrics().unwrap();
        assert_eq!((before.selections, before.calibrations), (2, 2));
        let actual = c.execute_adaptive(0, &[0.4, 0.2]).unwrap();
        let after = c.adaptive_metrics().unwrap();
        assert_eq!((after.selections, after.calibrations), (2, 2));
        assert_eq!(after.decision_hits, before.decision_hits + 1);
        assert_eq!(after.plan_hits, before.plan_hits + 1);
        assert_eq!(after.plan_builds, before.plan_builds);
        assert_eq!(
            (
                c.metrics().misses,
                c.metrics().evictions,
                c.metrics().resident_bytes
            ),
            (3, 2, 48)
        );
        assert_ne!(first, actual);
        let mut baseline = RealCatalog::open(&f.root, 4096, 48).unwrap();
        near(
            &actual,
            &baseline
                .execute_with_kernel(0, &[0.4, 0.2], GatedKernel::Faer)
                .unwrap(),
        );
    }
    #[test]
    fn reused_decision_cannot_bypass_reload_integrity() {
        let f = repeated();
        let mut c = RealCatalog::open(&f.root, 4096, 48).unwrap();
        cse(&mut c);
        c.execute_adaptive(0, &[0.2, 0.3]).unwrap();
        c.execute_adaptive(1, &[0.2, 0.3]).unwrap();
        let before = c.adaptive_metrics().unwrap();
        std::fs::write(f.root.join("expert-0.safetensors"), [0; 8]).unwrap();
        assert!(c.execute_adaptive(0, &[0.2, 0.3]).is_err());
        assert_eq!(c.adaptive_metrics().unwrap(), before);
        assert_eq!(c.metrics().load_failures, 1);
    }
    #[test]
    fn metadata_capacity_and_reset_are_independent_of_weight_cache() {
        let f = repeated();
        let mut c = RealCatalog::open(&f.root, 4096, 96).unwrap();
        enable(
            &mut c,
            AdaptiveConfig {
                max_decisions: 1,
                ..Default::default()
            },
        );
        for id in [0, 1, 0] {
            c.execute_adaptive(id, &[0.2, 0.3]).unwrap();
        }
        let m = c.adaptive_metrics().unwrap();
        assert_eq!((m.entries, m.selections, m.decision_evictions), (1, 3, 2));
        assert_eq!(c.metrics().misses, 2);
        assert_eq!(c.metrics().evictions, 0);
        let context = c.adaptive_context();
        assert!(
            c.set_adaptive(Some(AdaptiveConfig {
                max_decisions: 0,
                ..Default::default()
            }))
            .is_err()
        );
        assert_eq!(c.adaptive_context(), context);
        assert_eq!(c.adaptive_metrics().unwrap(), m);
        c.set_adaptive(Some(AdaptiveConfig {
            max_decisions: 2,
            ..Default::default()
        }))
        .unwrap();
        assert_ne!(c.adaptive_context(), context);
        assert_eq!(c.adaptive_metrics().unwrap().entries, 0);
        assert_eq!(c.metrics().resident_bytes, 96);
        c.execute_adaptive(0, &[0.2, 0.3]).unwrap();
        assert_eq!(c.metrics().misses, 2);
    }
    #[test]
    fn plan_only_eviction_rebuilds_indices_without_retuning() {
        let f = repeated();
        let mut c = RealCatalog::open(&f.root, 4096, 48).unwrap();
        cse(&mut c);
        c.execute_adaptive(0, &[0.2, 0.3]).unwrap();
        let bytes = c.adaptive_metrics().unwrap().plan_bytes;
        assert!(bytes > 0);
        enable(
            &mut c,
            AdaptiveConfig {
                allow_reassociation: true,
                calibration_ms: 1000,
                plan_payload_budget: bytes,
                ..Default::default()
            },
        );
        c.adaptive.as_deref_mut().unwrap().test_cse_win = true;
        for id in [0, 1, 0] {
            c.execute_adaptive(id, &[0.2, 0.3]).unwrap();
        }
        let m = c.adaptive_metrics().unwrap();
        assert_eq!((m.selections, m.calibrations, m.plan_rebuilds), (2, 2, 1));
        assert_eq!(m.plan_evictions, 2);
        assert!(m.plan_bytes <= bytes && m.peak_plan_bytes <= bytes);
    }
    #[test]
    fn plan_build_budget_falls_back_and_is_not_retried_on_weight_reload() {
        let f = repeated();
        let mut c = RealCatalog::open(&f.root, 4096, 48).unwrap();
        enable(
            &mut c,
            AdaptiveConfig {
                allow_reassociation: true,
                build_payload_budget: 1,
                ..Default::default()
            },
        );
        for id in [0, 1, 0] {
            c.execute_adaptive(id, &[0.2, 0.3]).unwrap();
        }
        let m = c.adaptive_metrics().unwrap();
        assert_eq!(
            (
                m.plan_builds,
                m.budget_rejections,
                m.selections,
                m.calibrations
            ),
            (2, 2, 2, 0)
        );
        assert_eq!(m.decision_hits, 1);
        assert_eq!(m.plan_bytes, 0);
    }
    #[test]
    fn catalog_provenance_namespaces_choices_and_profiling_is_independent() {
        let mut f = repeated();
        let mut c = RealCatalog::open(&f.root, 4096, 48).unwrap();
        cse(&mut c);
        let context = c.adaptive_context();
        c.execute_adaptive(0, &[0.2, 0.3]).unwrap();
        let before = c.adaptive_metrics().unwrap();
        c.set_profiling(true);
        c.execute_adaptive(0, &[0.2, 0.3]).unwrap();
        assert_eq!(c.profile().unwrap().expert_compute.calls, 1);
        assert_eq!(
            c.adaptive_metrics().unwrap().calibrations,
            before.calibrations
        );
        f.manifest["revision"] = json!("changed");
        f.save();
        let mut fresh = RealCatalog::open(&f.root, 4096, 48).unwrap();
        cse(&mut fresh);
        assert_ne!(fresh.adaptive_context(), context);
        assert_eq!(fresh.adaptive_decision(0).unwrap(), None);
        assert!(c.execute_adaptive(0, &[f32::NAN, 0.]).is_err());
        assert!(c.execute_adaptive(9, &[0., 0.]).is_err());
    }
    #[test]
    fn adaptive_routing_uses_same_router_and_aggregation() {
        let f = repeated();
        let mut c = RealCatalog::open(&f.root, 4096, 96).unwrap();
        cse(&mut c);
        let actual = c.infer_adaptive(&[0.2, 0.3]).unwrap();
        let expected = c.infer(&[0.2, 0.3]).unwrap();
        near(&actual, &expected);
        assert_eq!(c.adaptive_metrics().unwrap().cse_calls, 2);
    }
}
