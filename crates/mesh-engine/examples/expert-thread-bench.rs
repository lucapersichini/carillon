//! Local synthetic scaling of the expert worker threads (`Bf16GatedExpert::execute_threads`).
//! Models the expert work of ONE OLMoE decode token: 16 layers x top-8 = 128 distinct gated
//! experts, each gate/up 1024x2048 and down 2048x1024 as original BF16 words (1.61 GB in all),
//! every expert used once per pass so none stays in cache. Synthetic weights only; no model,
//! network or cloud resource. `expert-thread-bench [ROUNDS] [PASSES]` prints one JSON object per
//! thread budget; budgets rotate through the timing slots between rounds.
use mesh_engine::bf16::{Bf16GatedExpert, Bf16Kernel, Bf16Tensor};
use std::time::Instant;

const EXPERTS: usize = 128;
const HIDDEN: usize = 1024;
const INPUT: usize = 2048;

/// Finite words in [2^-7, 2^-6) of either sign, from a fixed linear congruential sequence.
fn words(count: usize, seed: u32) -> Vec<u16> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 16) as u16 & 0x807f) | 0x3c00
        })
        .collect()
}

fn expert(seed: u32) -> Bf16GatedExpert {
    let matrix = |rows, cols, salt| {
        Bf16Tensor::new(
            rows,
            cols,
            words(rows * cols, seed * 3 + salt),
            rows * cols * 2,
        )
        .unwrap()
    };
    Bf16GatedExpert::new(
        matrix(HIDDEN, INPUT, 0),
        matrix(HIDDEN, INPUT, 1),
        matrix(INPUT, HIDDEN, 2),
        3 * HIDDEN * INPUT * 2,
    )
    .unwrap()
}

/// One token's expert pass; returns an order-sensitive hash of every output bit.
fn pass(experts: &[Bf16GatedExpert], input: &[f32], threads: usize) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    for e in experts {
        let out = e
            .execute_threads(input, 1 << 20, Bf16Kernel::Auto, threads)
            .unwrap();
        for v in out {
            hash = (hash ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3);
        }
    }
    hash
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().unwrap())
        .collect();
    let (rounds, passes) = (*args.first().unwrap_or(&9), *args.get(1).unwrap_or(&4));
    assert!((1..=20).contains(&rounds) && (1..=20).contains(&passes));
    let experts: Vec<_> = (0..EXPERTS as u32).map(expert).collect();
    let weight_bytes: usize = experts.iter().map(|e| e.payload_bytes().unwrap()).sum();
    let input: Vec<f32> = (0..INPUT)
        .map(|i| (((i * 13) % 31) as f32 - 15.) / 13.)
        .collect();
    let budgets = [1usize, 2, 3, 4];
    let mut windows = vec![Vec::new(); budgets.len()];
    let mut reference = None;
    let mut identical = vec![true; budgets.len()];
    for round in 0..rounds {
        let mut order: Vec<usize> = (0..budgets.len())
            .map(|i| (i + round) % budgets.len())
            .collect();
        if round % 2 == 1 {
            order.reverse();
        }
        for i in order {
            let start = Instant::now();
            let mut digest = 0;
            for _ in 0..passes {
                digest = pass(&experts, &input, budgets[i]);
            }
            windows[i].push(start.elapsed().as_secs_f64() * 1e3 / passes as f64);
            let first = *reference.get_or_insert(digest);
            identical[i] &= digest == first;
        }
    }
    for (i, t) in budgets.iter().enumerate() {
        let mut w = windows[i].clone();
        w.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // Budgets share each round, so the per-round ratio cancels slow background periods.
        let mut ratios: Vec<f64> = (0..rounds).map(|r| windows[i][r] / windows[0][r]).collect();
        ratios.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "{{\"workload\":\"token_expert_pass_128_experts\",\"threads\":{t},\"median_ms\":{:.3},\"min_ms\":{:.3},\"max_ms\":{:.3},\"median_ratio_to_one_thread\":{:.3},\"windows\":{rounds},\"passes_per_window\":{passes},\"weight_bytes\":{weight_bytes},\"bit_identical_to_one_thread\":{}}}",
            w[w.len() / 2],
            w[0],
            w[w.len() - 1],
            ratios[ratios.len() / 2],
            identical[i]
        );
    }
}
