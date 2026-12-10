//! Peers of different memory take the shares a plan gives them, serve them from their own budgets and answer
//! like one peer that holds every expert. Authored BF16 experts; no network.
use super::{
    Peer,
    catalog_fixture::{EXPERTS, HIDDEN, INPUT, POLICY, fixture, transport},
    placement,
};
use mesh_engine::{ReferenceBackend, bf16::Bf16Kernel};
use mesh_model::RealCatalog;
use mesh_protocol::Advertisement;
use std::fs;

#[test]
fn peers_of_different_memory_serve_the_shares_a_plan_gives_them() {
    if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
        return;
    }
    let root = std::env::temp_dir().join(format!("mesh-placement-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fixture(&root);
    let size = placement::expert_size_bf16(INPUT, HIDDEN).unwrap();
    assert_eq!((size.reserve, size.expected), (49_152, 38_329));
    // Budgets that admit 2, 4 and 6 of the twelve experts: the last one reserved in full, the others as expected.
    let budgets = [
        2 * size.expected - size.expected + size.reserve + 100,
        3 * size.expected + size.reserve + 100,
        5 * size.expected + size.reserve + 100,
    ];
    let tls = transport();
    // A peer states its budget before it has a shard: the probe serves no expert yet.
    let probes: Vec<Advertisement> = budgets
        .iter()
        .map(|&budget| {
            let catalog = RealCatalog::open(&root, 64 << 20, budget as usize).unwrap();
            Peer::with_real_experts_policy(catalog, Vec::new(), &tls, POLICY)
                .unwrap()
                .advertisement()
                .clone()
        })
        .collect();
    assert_eq!(
        probes
            .iter()
            .map(|a| a.memory_budget_bytes)
            .collect::<Vec<_>>(),
        budgets.map(Some)
    );
    let plan = placement::plan_from_advertisements(&probes, None, size).unwrap();
    assert_eq!(plan.counts(), [2, 4, 6]);
    // A model the peers cannot hold between them is refused up front, and so is a peer that states nothing.
    let mut short = probes.clone();
    short[2].memory_budget_bytes = Some(size.reserve + 100);
    let error = placement::plan_from_advertisements(&short, None, size).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::OutOfMemory);
    short[1].memory_budget_bytes = None;
    assert!(placement::plan_from_advertisements(&short, None, size).is_err());
    let mut other_model = probes.clone();
    other_model[1].model_id = [9; 32];
    assert!(placement::plan_from_advertisements(&other_model, None, size).is_err());
    assert!(placement::plan_from_advertisements(&probes, Some(&[1, 2]), size).is_err());

    // Each peer admits the shard it was given inside its own budget, without evicting anything.
    let x: Vec<f32> = (0..INPUT)
        .map(|j| 0.5 * (((j * 17 + 3) % 101) as f32 / 101. - 0.5))
        .collect();
    let mut reference = RealCatalog::open(&root, 64 << 20, 1 << 30).unwrap();
    let mut served = 0;
    for (i, &budget) in budgets.iter().enumerate() {
        let experts = plan.experts_of(i);
        let catalog = RealCatalog::open(&root, 64 << 20, budget as usize).unwrap();
        let peer =
            Peer::with_resident_real_experts(catalog, experts.clone(), &tls, POLICY).unwrap();
        let stats = peer.model().real_stats().unwrap().unwrap();
        let resident = stats.resident.unwrap();
        assert_eq!(resident.expert_ids.len(), experts.len());
        assert!(resident.resident_bytes <= budget as usize, "peer {i}");
        assert_eq!(stats.cache.evictions, 0);
        // And answers exactly like the one catalog that holds every expert.
        for &expert in &experts {
            let want = reference
                .execute_bf16(expert as usize, &x, Bf16Kernel::Auto)
                .unwrap();
            let got = peer
                .model()
                .execute_expert(expert as usize, &x, &ReferenceBackend)
                .unwrap();
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "expert {expert} on peer {i}"
            );
            served += 1;
        }
    }
    assert_eq!(served, EXPERTS);
    // One expert more than the budget admits is refused by the peer itself.
    let catalog = RealCatalog::open(&root, 64 << 20, budgets[0] as usize).unwrap();
    let too_many: Vec<u32> = (0..3).collect();
    assert!(Peer::with_resident_real_experts(catalog, too_many, &tls, POLICY).is_err());
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn f32_experts_are_planned_at_their_full_size() {
    let size = placement::expert_size_f32(INPUT, HIDDEN).unwrap();
    assert_eq!((size.reserve, size.expected), (98_304, 98_304));
    assert!(placement::expert_size_f32(0, 1).is_err());
    assert!(placement::expert_size_f32(usize::MAX, 2).is_err());
    assert!(placement::plan_from_advertisements(&[], None, size).is_err());
}
