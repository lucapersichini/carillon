//! The wire a ring writes its tokens on, chosen by the ring itself from what a token's sums take on its network
//! (PERF-277). The 4-bit wire carries 39 percent fewer bytes than the 8-bit one and, on a network of 1,500-byte
//! packets, about half the datagrams of a token; it also costs more quality (PERF-264: inside the project's rule,
//! +0.020 nats a token against the 8-bit wire's +0.005). So it is taken only where it saves enough.

use crate::Result;
use crate::allreduce::{Exchange, Wire, butterfly_sum, butterfly_sum_wire};
use crate::fine::{Fine, Kind};
use std::time::Instant;

/// 4-bit integers with an FP16 scale every 16 values: 5 bits a value against the 8-bit wire's 8.25.
pub const INT4: Wire = Wire::Fine(Fine {
    kind: Kind::Int4,
    block: 16,
});

/// The least the 4-bit wire must shorten a token's sums by to be taken: in milliseconds, and as a share of what they
/// take on the 8-bit wire. Both, so that a fast network keeps the 8-bit wire and a noisy reading does not decide.
pub const LEAST_SAVED_MS: f64 = 1.;
pub const LEAST_SAVED_SHARE: f64 = 0.15;

/// What a token's sums take on each of the two wires, in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WireTimes {
    pub q8_ms: f64,
    pub int4_ms: f64,
}

impl WireTimes {
    /// The wire to write on.
    pub fn wire(self) -> Wire {
        let saved = self.q8_ms - self.int4_ms;
        if saved >= LEAST_SAVED_MS && saved >= LEAST_SAVED_SHARE * self.q8_ms {
            INT4
        } else {
            Wire::Q8
        }
    }
}

/// Times a token's sums on both wires; every node of the ring calls it at once, with the same numbers and with its
/// links set as they will be used. `values`: the values of one sum of a token being written; `of_a_token`: the sums a
/// token takes. After one round that does not count, `rounds` rounds of `sums` sums on each wire, the wires alternated;
/// a wire's time is its median round's. Node 0's times are given to every node, so that all choose alike.
pub fn time_wires<E: Exchange>(
    me: usize,
    nodes: usize,
    link: &mut E,
    values: usize,
    of_a_token: usize,
    (sums, rounds): (usize, usize),
) -> Result<WireTimes> {
    let (sums, rounds) = (sums.max(1), rounds.max(1));
    // numbers of both signs and several sizes, the same on every node
    let template: Vec<f32> = (0..values)
        .map(|i| (i.wrapping_mul(7_919) % 2_001) as f32 / 1_000. - 1.)
        .collect();
    let mut work = template.clone();
    let mut took = [Vec::with_capacity(rounds), Vec::with_capacity(rounds)];
    for round in 0..=rounds {
        for which in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
            let wire = [Wire::Q8, INT4][which];
            let started = Instant::now();
            for _ in 0..sums {
                work.copy_from_slice(&template);
                butterfly_sum_wire(me, nodes, &mut work, link, wire)?;
            }
            if round > 0 {
                took[which]
                    .push(started.elapsed().as_secs_f64() * 1e3 / sums as f64 * of_a_token as f64);
            }
        }
    }
    let [q8, int4] = took.map(|mut all| {
        all.sort_by(f64::total_cmp);
        all[all.len() / 2] as f32
    });
    // node 0's two numbers, the others add zeros
    let mut agreed = if me == 0 { [q8, int4] } else { [0.; 2] };
    butterfly_sum(me, nodes, &mut agreed, link)?;
    Ok(WireTimes {
        q8_ms: f64::from(agreed[0]),
        int4_ms: f64::from(agreed[1]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemotron_ring::channel_links;

    #[test]
    fn the_four_bit_wire_is_taken_only_where_it_saves_enough() {
        let wire = |q8_ms, int4_ms| WireTimes { q8_ms, int4_ms }.wire();
        // about the real ring at 1 Gbit/s (derived): 8 ms on the 8-bit wire, 5 on the 4-bit one
        assert_eq!(wire(8., 5.), INT4);
        // a fast network: too few milliseconds to save
        assert_eq!(wire(1.5, 0.9), Wire::Q8);
        // a long wait that the bytes hardly change
        assert_eq!(wire(20., 18.5), Wire::Q8);
        assert_eq!(wire(8., 9.), Wire::Q8);
        assert_eq!(wire(0., 0.), Wire::Q8);
    }

    #[test]
    fn every_node_gets_the_same_two_times() {
        for nodes in [1_usize, 2, 4, 8] {
            let all: Vec<WireTimes> = std::thread::scope(|scope| {
                let handles: Vec<_> = channel_links(nodes)
                    .into_iter()
                    .enumerate()
                    .map(|(me, mut link)| {
                        scope.spawn(move || {
                            time_wires(me, nodes, &mut link, 64, 80, (3, 3)).expect("timed")
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a node"))
                    .collect()
            });
            assert!(
                all.iter().all(|times| *times == all[0]),
                "{nodes} nodes: {all:?}"
            );
            assert!(all[0].q8_ms >= 0. && all[0].int4_ms >= 0.);
        }
    }
}
