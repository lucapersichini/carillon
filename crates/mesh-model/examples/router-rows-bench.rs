//! Local reading of what the session peer pays for the router of a layer, row by row (ADR 0100, after PERF-157).
//!
//! The second launch's counters leave a part of every pass that is neither an exchange nor the head: about a fifth of a pass of 5 rows (26 of 126 ms), growing with the rows. The
//! multi-row path of the layer (`execute_sparse_tokens`, used by every pass of guessed tokens) routes each row with `route`, which projects the 2,048-wide row on the 128 router rows
//! with eight rows at a time (`exact::dot_rows`); the one-token path (`execute_sparse_grouped_with`, used by the plain decode) gives `route_with` the transpose of the router, which
//! advances 32 chains at once. Both give the same bits. This example times both on Qwen3-30B-A3B's router (128 x 2,048, top 8), and the whole `execute_sparse_tokens` with an
//! expert provider that returns zeros, for 1, 5, 9 and 16 rows. Pin it to the cores of a node-sized machine: `cmd /c start "" /wait /b /affinity F router-rows-bench`.
use mesh_engine::{
    Tensor, exact,
    gated::{RoutingNormalization, route, route_with},
};
use mesh_model::execute_sparse_tokens_with;
use std::time::Instant;

const EXPERTS: usize = 128;
const HIDDEN: usize = 2048;
const TOP_K: usize = 8;
const BUDGET: usize = 1 << 30;

fn median_us(mut micros: Vec<f64>) -> f64 {
    micros.sort_by(f64::total_cmp);
    micros[micros.len() / 2]
}
fn main() {
    // A router and rows of the size and spread of the model's (BF16-like values, so the logits are not degenerate).
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    let router = Tensor::new(
        EXPERTS,
        HIDDEN,
        (0..EXPERTS * HIDDEN).map(|_| next() * 0.2).collect(),
    )
    .unwrap();
    let transposed = exact::transpose(router.data(), EXPERTS, HIDDEN);
    let rows: Vec<Vec<f32>> = (0..16)
        .map(|_| (0..HIDDEN).map(|_| next() * 4.0).collect())
        .collect();
    let normalization = RoutingNormalization::SelectedSoftmax;

    // The same routes, bit for bit.
    for row in &rows {
        let a = route(&router, row, TOP_K, normalization, BUDGET).unwrap();
        let b = route_with(
            &router,
            Some(&transposed),
            row,
            TOP_K,
            normalization,
            BUDGET,
        )
        .unwrap();
        assert!(
            a.iter()
                .zip(&b)
                .all(|(x, y)| x.expert == y.expert && x.weight.to_bits() == y.weight.to_bits())
        );
    }
    println!("one row, a router of {EXPERTS} x {HIDDEN}, median of 3 x 300 calls after a warm-up:");
    for (name, transposed) in [
        ("route (as the passes of several rows do)", None),
        (
            "route_with the transpose (as the plain token does)",
            Some(&transposed[..]),
        ),
    ] {
        for _ in 0..300 {
            std::hint::black_box(
                route_with(&router, transposed, &rows[0], TOP_K, normalization, BUDGET).unwrap(),
            );
        }
        let mut readings = Vec::new();
        for batch in 0..3 {
            let started = Instant::now();
            for i in 0..300 {
                std::hint::black_box(
                    route_with(
                        &router,
                        transposed,
                        &rows[(batch + i) % 16],
                        TOP_K,
                        normalization,
                        BUDGET,
                    )
                    .unwrap(),
                );
            }
            readings.push(started.elapsed().as_secs_f64() * 1e6 / 300.0);
        }
        println!("  {name:<52} {:>7.1} us a row", median_us(readings));
    }

    println!(
        "\nexecute_sparse_tokens_with (the router for every row, the groups, the sum), the experts' provider returning zeros.\nBefore the correction of 2026-11-08 (the router without the transpose, a sum that tested every value inside its loop) it took 574 to 655 us a layer at 5 rows, 1,049 to 1,512 at 9, 1,876 to 2,764 at 16:"
    );
    for (name, transposed) in [
        ("without the transpose (the new sum)", None),
        (
            "with the transpose (as the layer does now)",
            Some(&transposed[..]),
        ),
    ] {
        println!(" {name}:");
        for count in [1usize, 5, 9, 16] {
            let hidden = Tensor::new(count, HIDDEN, rows[..count].concat()).unwrap();
            let mut readings = Vec::new();
            for batch in 0..5 {
                let calls = 200;
                let started = Instant::now();
                for _ in 0..calls + if batch == 0 { 50 } else { 0 } {
                    let out = execute_sparse_tokens_with(
                        &router,
                        transposed,
                        &hidden,
                        TOP_K,
                        normalization,
                        BUDGET,
                        |groups| {
                            Ok(groups
                                .iter()
                                .map(|g| vec![0f32; g.tokens.len() * HIDDEN])
                                .collect())
                        },
                    )
                    .unwrap();
                    std::hint::black_box(out);
                }
                if batch > 0 {
                    readings.push(started.elapsed().as_secs_f64() * 1e6 / calls as f64);
                }
            }
            let total = median_us(readings);
            println!(
                "  {count:>2} rows: {total:>7.1} us a layer, {:>6.1} us a row; over 48 layers {:>6.2} ms a pass",
                total / count as f64,
                total * 48.0 / 1000.0
            );
        }
    }
}
