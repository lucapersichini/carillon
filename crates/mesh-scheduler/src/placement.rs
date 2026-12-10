//! Byte-aware placement of experts on peers (ADR 0071): which peer owns which expert, given what each peer
//! admits to hold. Pure arithmetic over caller-supplied numbers, like the rest of this crate: it measures
//! nothing and trusts no peer. A peer that over-states its budget fails its own residency admission, which is
//! the enforcement; the plan is advisory.
use std::{error::Error, fmt};

/// Most experts of a model (the protocol bound) and most peers one plan covers.
pub const MAX_EXPERTS: usize = 4096;
pub const MAX_PEERS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacementError {
    /// No experts, too many, no peers, too many, or sizes that make no sense.
    InvalidInput,
    /// The peers together admit fewer experts than the model has.
    InsufficientCapacity { needed: usize, available: usize },
}
impl fmt::Display for PlacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput => write!(f, "placement: invalid input"),
            Self::InsufficientCapacity { needed, available } => write!(
                f,
                "placement: the peers admit {available} of the {needed} experts"
            ),
        }
    }
}
impl Error for PlacementError {}

/// What one expert costs a peer in decoded payload bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertSize {
    /// The most it can occupy while it loads (the plain words): the cache reserves this before a load.
    pub reserve: u64,
    /// What it is expected to occupy once resident (smaller with the split layout, ADR 0069).
    pub expected: u64,
}

/// What one peer offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerBudget {
    /// The decoded-payload bytes the peer admits for experts (its own overhead already taken out).
    pub budget: u64,
    /// Relative share of the experts the peer should serve, for example its measured speed; 0 means in
    /// proportion to what it can hold.
    pub weight: u64,
}

/// The most experts a budget admits: `n` experts fit when `expected * (n - 1) + reserve <= budget`, the rule
/// of a resident shard's admission (ADR 0070): the first `n - 1` at the size they are expected to occupy and
/// the last at its full reservation.
pub fn max_experts(budget: u64, size: ExpertSize) -> usize {
    if size.expected == 0 || size.expected > size.reserve || budget < size.reserve {
        return 0;
    }
    usize::try_from(1 + (budget - size.reserve) / size.expected).unwrap_or(usize::MAX)
}

/// Which peer owns each expert.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placement {
    owners: Vec<u16>,
    counts: Vec<usize>,
}
impl Placement {
    /// Peer (index into the plan's peers) that owns `expert`.
    pub fn owner(&self, expert: u32) -> Option<usize> {
        self.owners.get(expert as usize).map(|&p| usize::from(p))
    }
    /// How many experts each peer owns.
    pub fn counts(&self) -> &[usize] {
        &self.counts
    }
    /// The experts of `peer`, ascending: the inventory it must preload and advertise.
    pub fn experts_of(&self, peer: usize) -> Vec<u32> {
        self.owners
            .iter()
            .enumerate()
            .filter(|&(_, &p)| usize::from(p) == peer)
            .map(|(expert, _)| expert as u32)
            .collect()
    }
    pub fn experts(&self) -> usize {
        self.owners.len()
    }
}

/// Places `experts` on `peers` so that every peer stays within what it admits and the load (experts over
/// weight) is as even as it can be: expert after expert goes to the peer that would then be least loaded,
/// ties to the lowest index. Equal peers therefore get `expert % peers`, as the laboratory shards did.
pub fn plan(
    experts: usize,
    size: ExpertSize,
    peers: &[PeerBudget],
) -> Result<Placement, PlacementError> {
    if experts == 0
        || experts > MAX_EXPERTS
        || peers.is_empty()
        || peers.len() > MAX_PEERS
        || size.reserve == 0
        || size.expected == 0
        || size.expected > size.reserve
    {
        return Err(PlacementError::InvalidInput);
    }
    let room: Vec<usize> = peers
        .iter()
        .map(|p| max_experts(p.budget, size).min(experts))
        .collect();
    let available: usize = room.iter().sum();
    if available < experts {
        return Err(PlacementError::InsufficientCapacity {
            needed: experts,
            available,
        });
    }
    // A peer with no weight shares in proportion to what it can hold.
    let weight: Vec<u128> = peers
        .iter()
        .zip(&room)
        .map(|(p, &r)| u128::from(if p.weight == 0 { r as u64 } else { p.weight }).max(1))
        .collect();
    let mut counts = vec![0usize; peers.len()];
    let mut owners = Vec::with_capacity(experts);
    for _ in 0..experts {
        // Least (count + 1) / weight among the peers with room; compare by cross-multiplication.
        let mut best: Option<usize> = None;
        for i in (0..peers.len()).filter(|&i| counts[i] < room[i]) {
            best = match best {
                Some(b)
                    if (counts[i] as u128 + 1) * weight[b]
                        >= (counts[b] as u128 + 1) * weight[i] =>
                {
                    Some(b)
                }
                _ => Some(i),
            };
        }
        let chosen = best.expect("the peers together have room for every expert");
        counts[chosen] += 1;
        owners.push(chosen as u16);
    }
    Ok(Placement { owners, counts })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    /// An expert of 12MiB of plain words that occupies 9MiB once resident.
    const SIZE: ExpertSize = ExpertSize {
        reserve: 12 * MIB,
        expected: 9 * MIB,
    };
    fn peer(budget: u64) -> PeerBudget {
        PeerBudget { budget, weight: 0 }
    }
    fn weighted(budget: u64, weight: u64) -> PeerBudget {
        PeerBudget { budget, weight }
    }

    #[test]
    fn a_budget_admits_the_experts_whose_last_one_is_reserved_in_full() {
        assert_eq!(max_experts(11 * MIB, SIZE), 0);
        assert_eq!(max_experts(12 * MIB, SIZE), 1);
        assert_eq!(max_experts(21 * MIB - 1, SIZE), 1);
        assert_eq!(max_experts(21 * MIB, SIZE), 2);
        // 256 experts: 255 * 9 + 12 = 2,307MiB, the shard of PERF-104 in 2,400MiB.
        assert_eq!(max_experts(2307 * MIB, SIZE), 256);
        assert_eq!(max_experts(2307 * MIB - 1, SIZE), 255);
        for size in [
            ExpertSize {
                reserve: 10,
                expected: 0,
            },
            ExpertSize {
                reserve: 10,
                expected: 11,
            },
        ] {
            assert_eq!(max_experts(100, size), 0);
        }
    }

    #[test]
    fn equal_peers_get_the_modulo_placement_of_the_laboratory_shards() {
        let placement = plan(1024, SIZE, &[peer(3072 * MIB); 4]).unwrap();
        assert_eq!(placement.counts(), [256; 4]);
        for expert in 0..1024u32 {
            assert_eq!(placement.owner(expert), Some(expert as usize % 4));
        }
        assert_eq!(placement.owner(1024), None);
        assert_eq!(
            placement.experts_of(1),
            (1..1024).step_by(4).collect::<Vec<u32>>()
        );
        assert_eq!(placement.experts(), 1024);
    }

    #[test]
    fn unequal_peers_get_shares_in_proportion_to_what_they_hold_and_none_exceeds_its_room() {
        // Three PCs of 2, 4 and 8GiB of expert budget for a model of 1,024 experts: none is capped by the model.
        let peers = [peer(2048 * MIB), peer(4096 * MIB), peer(8192 * MIB)];
        let room: Vec<f64> = peers
            .iter()
            .map(|p| max_experts(p.budget, SIZE) as f64)
            .collect();
        let total: f64 = room.iter().sum();
        let placement = plan(1024, SIZE, &peers).unwrap();
        let counts = placement.counts();
        assert_eq!(counts.iter().sum::<usize>(), 1024);
        for ((count, room), p) in counts.iter().zip(&room).zip(&peers) {
            assert!(*count <= max_experts(p.budget, SIZE));
            assert!(
                (*count as f64 - 1024. * room / total).abs() <= 1.,
                "{counts:?}"
            );
        }
        // The inventories partition the model: every expert has exactly one owner.
        let mut seen = vec![false; 1024];
        for peer in 0..3 {
            for expert in placement.experts_of(peer) {
                assert!(!seen[expert as usize]);
                seen[expert as usize] = true;
            }
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn no_peer_is_given_more_than_it_admits_and_peers_beyond_the_model_share_evenly() {
        // One peer admits 10 experts; the other two could hold the whole model of 100.
        let small = peer(9 * 9 * MIB + 12 * MIB);
        assert_eq!(max_experts(small.budget, SIZE), 10);
        let placement = plan(100, SIZE, &[small, peer(1 << 40), peer(1 << 40)]).unwrap();
        assert!(placement.counts()[0] <= 10);
        assert_eq!(placement.counts().iter().sum::<usize>(), 100);
        assert!(placement.counts()[1].abs_diff(placement.counts()[2]) <= 1);
        // A peer that can only hold what is left is filled to its room.
        let placement = plan(
            100,
            SIZE,
            &[weighted(9 * 9 * MIB + 12 * MIB, 1000), weighted(1 << 40, 1)],
        )
        .unwrap();
        assert_eq!(placement.counts(), [10, 90]);
    }

    #[test]
    fn weights_steer_the_split_within_the_room() {
        let placement = plan(400, SIZE, &[weighted(1 << 40, 1), weighted(1 << 40, 3)]).unwrap();
        assert_eq!(placement.counts(), [100, 300]);
        // A heavy weight cannot push a peer past what it admits.
        let tight = [weighted(48 * 9 * MIB + 12 * MIB, 100), weighted(1 << 40, 1)];
        assert_eq!(max_experts(tight[0].budget, SIZE), 49);
        assert_eq!(plan(400, SIZE, &tight).unwrap().counts(), [49, 351]);
    }

    #[test]
    fn the_plan_is_deterministic_and_refuses_what_does_not_fit_or_make_sense() {
        let peers = [peer(1000 * MIB), peer(700 * MIB), peer(900 * MIB)];
        assert_eq!(
            plan(200, SIZE, &peers).unwrap(),
            plan(200, SIZE, &peers).unwrap()
        );
        let room: usize = peers.iter().map(|p| max_experts(p.budget, SIZE)).sum();
        assert!(plan(room, SIZE, &peers).is_ok());
        assert_eq!(
            plan(room + 1, SIZE, &peers),
            Err(PlacementError::InsufficientCapacity {
                needed: room + 1,
                available: room
            })
        );
        for bad in [
            plan(0, SIZE, &peers),
            plan(MAX_EXPERTS + 1, SIZE, &peers),
            plan(10, SIZE, &[]),
            plan(10, SIZE, &[peer(MIB); MAX_PEERS + 1]),
            plan(
                10,
                ExpertSize {
                    reserve: 0,
                    expected: 0,
                },
                &peers,
            ),
            plan(
                10,
                ExpertSize {
                    reserve: 5,
                    expected: 6,
                },
                &peers,
            ),
        ] {
            assert_eq!(bad, Err(PlacementError::InvalidInput));
        }
        // A peer that cannot even take one expert contributes nothing.
        assert_eq!(
            plan(1, SIZE, &[peer(MIB)]),
            Err(PlacementError::InsufficientCapacity {
                needed: 1,
                available: 0
            })
        );
        let placement = plan(5, SIZE, &[peer(MIB), peer(1 << 40)]).unwrap();
        assert_eq!(placement.counts(), [0, 5]);
        assert!(placement.experts_of(0).is_empty());
    }
}
