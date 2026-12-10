//! Prints how a model's experts would be placed on peers of different memory (ADR 0071). Read-only, no network.
//!
//! `plan-placement --experts N --input I --hidden H [--dtype bf16|f32] PEER...` where each `PEER` is
//! `MIB[:WEIGHT]`, the decoded-payload budget the peer admits for experts and, optionally, its relative share.
//! BF16 experts are planned at the size the resident layout gives them (the split layout of ADR 0069, whose
//! size depends on the CPU running this tool: without AVX2/FMA they are planned as plain words).
use mesh_peer::placement::{expert_size_bf16, expert_size_f32};
use mesh_scheduler::placement::{PeerBudget, max_experts, plan};
use serde_json::json;

fn usage() -> ! {
    eprintln!(
        "usage: plan-placement --experts N --input I --hidden H [--dtype bf16|f32] MIB[:WEIGHT]..."
    );
    std::process::exit(2)
}

fn number(value: Option<String>) -> usize {
    value
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| usage())
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut experts, mut input, mut hidden, mut bf16) = (0, 0, 0, true);
    let mut peers = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--experts" => experts = number(args.next()),
            "--input" => input = number(args.next()),
            "--hidden" => hidden = number(args.next()),
            "--dtype" => match args.next().as_deref() {
                Some("bf16") => bf16 = true,
                Some("f32") => bf16 = false,
                _ => usage(),
            },
            peer => {
                let (mib, weight) = peer.split_once(':').unwrap_or((peer, "0"));
                let (mib, weight): (u64, u64) = (
                    mib.parse().unwrap_or_else(|_| usage()),
                    weight.parse().unwrap_or_else(|_| usage()),
                );
                peers.push(PeerBudget {
                    budget: mib.checked_mul(1 << 20).unwrap_or_else(|| usage()),
                    weight,
                });
            }
        }
    }
    if experts == 0 || input == 0 || hidden == 0 {
        usage();
    }
    let size = if bf16 {
        expert_size_bf16(input, hidden)
    } else {
        expert_size_f32(input, hidden)
    }
    .unwrap_or_else(|_| usage());
    let report = match plan(experts, size, &peers) {
        Ok(placement) => json!({
            "experts": experts,
            "expert_reserve_bytes": size.reserve,
            "expert_expected_bytes": size.expected,
            "peers": peers.iter().enumerate().map(|(i, p)| {
                let owned = placement.experts_of(i);
                json!({
                    "budget_bytes": p.budget,
                    "weight": p.weight,
                    "admits_experts": max_experts(p.budget, size),
                    "experts": owned.len(),
                    "expected_resident_bytes": if owned.is_empty() { 0 } else { (owned.len() as u64 - 1) * size.expected + size.reserve },
                    "first_experts": owned.iter().take(8).collect::<Vec<_>>(),
                })
            }).collect::<Vec<_>>(),
        }),
        Err(error) => json!({"error": error.to_string()}),
    };
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    if report.get("error").is_some() {
        std::process::exit(1);
    }
}
