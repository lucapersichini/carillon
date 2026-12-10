//! Local synthetic scaling of the opt-in dense thread budget (`FaerThreads`).
//! Models the dense work of ONE OLMoE decode token: 64 attention projections of 2048x2048
//! (16 layers x q/k/v/o, 1.07 GB, each a distinct matrix so none stays in cache between uses)
//! plus the 50304x2048 vocabulary head (412 MB). Synthetic weights only; no model, network or
//! cloud resource. `dense-thread-bench [ROUNDS] [PASSES]` prints one JSON object per
//! (workload, thread budget); budgets rotate through the timing slots between rounds.
use mesh_engine::{OutputHead, ProjectionKernel, RmsNorm, Tensor};
use std::time::Instant;

const LAYER_PROJECTIONS: usize = 64;

fn head(vocab: usize, hidden: usize, salt: usize) -> OutputHead {
    let weights = Tensor::new(
        vocab,
        hidden,
        (0..vocab * hidden)
            .map(|i| (((i * 7 + salt) % 23) as f32 - 11.) / 17.)
            .collect(),
    )
    .unwrap();
    OutputHead::new(RmsNorm::new(vec![1.; hidden], 1e-5).unwrap(), weights).unwrap()
}

/// One token's dense pass; returns an order-sensitive hash of every output bit.
fn pass(heads: &[OutputHead], input: &Tensor, budget: usize) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    for h in heads {
        for v in h.forward(input, budget).unwrap().data() {
            hash = (hash ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3);
        }
    }
    hash
}

/// Times one workload (one or more groups of projections) for every thread budget.
fn measure(
    label: &str,
    groups: &mut [&mut Vec<OutputHead>],
    input: &Tensor,
    rounds: usize,
    passes: usize,
) {
    let budget = 64 * 1024 * 1024;
    let budgets = [1usize, 2, 3, 4];
    let weight_bytes: usize = groups
        .iter()
        .flat_map(|g| g.iter())
        .map(|h| h.vocabulary_size() * h.hidden_size() * 4)
        .sum();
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
            let kernel = ProjectionKernel::faer_threads(budgets[i]).unwrap();
            groups
                .iter_mut()
                .flat_map(|g| g.iter_mut())
                .for_each(|h| h.set_projection_kernel(kernel));
            let start = Instant::now();
            let mut digest = 0;
            for _ in 0..passes {
                digest = groups.iter().fold(0, |d, g| d ^ pass(g, input, budget));
            }
            windows[i].push(start.elapsed().as_secs_f64() * 1e3 / passes as f64);
            let first = *reference.get_or_insert(digest);
            identical[i] &= digest == first;
        }
    }
    for (i, t) in budgets.iter().enumerate() {
        let mut w = windows[i].clone();
        w.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "{{\"workload\":\"{label}\",\"threads\":{t},\"median_ms\":{:.3},\"min_ms\":{:.3},\"max_ms\":{:.3},\"windows\":{rounds},\"passes_per_window\":{passes},\"weight_bytes\":{weight_bytes},\"bit_identical_to_one_thread\":{}}}",
            w[w.len() / 2],
            w[0],
            w[w.len() - 1],
            identical[i]
        );
    }
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().unwrap())
        .collect();
    let (rounds, passes) = (*args.first().unwrap_or(&9), *args.get(1).unwrap_or(&4));
    assert!((1..=20).contains(&rounds) && (1..=20).contains(&passes));
    let hidden = 2048;
    let input = Tensor::new(
        1,
        hidden,
        (0..hidden)
            .map(|i| (((i * 13) % 31) as f32 - 15.) / 13.)
            .collect(),
    )
    .unwrap();
    let mut layers: Vec<OutputHead> = (0..LAYER_PROJECTIONS)
        .map(|s| head(hidden, hidden, s))
        .collect();
    let mut vocabulary = vec![head(50304, hidden, 5)];
    measure(
        "token_dense_pass_64_projections_plus_head",
        &mut [&mut layers, &mut vocabulary],
        &input,
        rounds,
        passes,
    );
    measure(
        "vocabulary_head_50304x2048",
        &mut [&mut vocabulary],
        &input,
        rounds,
        passes,
    );
}
