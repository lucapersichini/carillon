//! What the PC that decides does with what it hears (one PC at a time: the one with the smallest name among those heard): when the ring in force is kept, stopped or replaced. Nothing here touches the network or the
//! disk.
use super::files::Model;
use super::plan::{self, Id, Pc};
use super::wire::{NodeState, Phase, Plan};
use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

/// How long things are waited for.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    /// A PC not heard for this long is gone. Longer than the 10 s a node waits for a partner: a PC that is off is noticed first by the nodes themselves, and the ring made then leaves out a PC silent for half of
    /// this. Shorter, a supervisor only slow to be heard would break a good ring (silences of up to 8 s were met under load, PERF-352), and forming a ring again costs every node reading its share.
    pub lost: Duration,
    /// How long a ring must have been possible before it is formed, and a supervisor must have listened before it decides.
    pub settle: Duration,
    /// How long a member may take to take its place, and the whole ring to form (every node reads its share first).
    pub adopt: Duration,
    pub form: Duration,
    /// A ring is replaced by a larger one only when nobody asked for this long.
    pub idle: Duration,
    /// A PC whose node could not read its share twice within this long is left out for as long.
    pub exclude: Duration,
    /// A ring that stood this long before it broke is formed again at once; one that did not, after a growing wait.
    pub steady: Duration,
    /// How long the list of PCs must be unchanged before the files are dealt anew.
    pub roster: Duration,
    /// How long the PCs there must have been short of the ring their number could form (none at all, when both of a pair are gone) before the files are dealt among them alone.
    pub away: Duration,
    /// How long no ring at all must have been possible, one having formed, before the files that make one are copied first.
    pub rescue: Duration,
    /// A PC given such files that gets no further for this long is passed over where another can take its place.
    pub stuck: Duration,
}

impl Default for Timing {
    fn default() -> Self {
        let s = Duration::from_secs;
        Timing {
            lost: s(12),
            settle: s(5),
            adopt: s(20),
            form: s(600),
            idle: s(60),
            exclude: s(600),
            steady: s(60),
            roster: s(30),
            away: s(60),
            rescue: s(15),
            stuck: s(90),
        }
    }
}

/// A PC heard now (this one among them).
#[derive(Clone, Debug)]
pub struct Peer {
    pub id: Id,
    pub held: u16,
    pub model: Option<Model>,
    pub front: bool,
    /// It only asks (`--guest`): it holds nothing and is given nothing, and takes no place in a ring.
    pub guest: bool,
    pub busy: bool,
    /// Not heard for some seconds, though not long enough to be gone: it is not taken into a new ring.
    pub quiet: bool,
    /// The file it is copying, and how much of it has arrived.
    pub copying: Option<(u8, u64)>,
    pub node: NodeState,
}

/// The files no PC there holds (of the ring's model): without them no ring of any size.
pub fn missing(peers: &[Peer]) -> u16 {
    !with_files(peers).iter().fold(0, |all, pc| all | pc.held)
}

/// Whether a PC's files get further than they ever were: a file more, or more of a file than had ever arrived (a copy that fails and begins again is no further until it passes where it broke off).
#[derive(Default)]
pub struct Advance {
    held: u16,
    most: BTreeMap<u8, u64>,
}

impl Advance {
    pub fn step(&mut self, held: u16, copying: Option<(u8, u64)>) -> bool {
        let mut further = held & !self.held != 0;
        self.held |= held;
        if let Some((file, done)) = copying
            && done > self.most.get(&file).copied().unwrap_or(0)
        {
            self.most.insert(file, done);
            further = true;
        }
        further
    }
}

/// A PC given files ahead of everything else: those of its place in the ring to be made, how far it got and since when it got no further.
struct Given {
    files: u16,
    advance: Advance,
    moved: Instant,
}

/// The model the ring is made of: of the PC people ask from where it has files, or else of the most PCs.
pub fn model_of(peers: &[Peer]) -> Option<Model> {
    if let Some(front) = peers
        .iter()
        .filter(|p| p.front && p.held != 0)
        .min_by_key(|p| p.id)
    {
        return front.model;
    }
    let mut count: BTreeMap<Model, usize> = BTreeMap::new();
    for p in peers.iter().filter(|p| p.held != 0) {
        *count.entry(p.model?).or_default() += 1;
    }
    count
        .into_iter()
        .max_by_key(|&(model, n)| (n, std::cmp::Reverse(model)))
        .map(|(model, _)| model)
}

/// The PCs that hold files of the ring's model, as the planner sees them.
pub fn with_files(peers: &[Peer]) -> Vec<Pc> {
    let model = model_of(peers);
    peers
        .iter()
        .filter(|p| p.held != 0 && p.model == model)
        .map(|p| Pc {
            id: p.id,
            held: p.held,
            front: p.front,
            place: None,
            wanted: 0,
        })
        .collect()
}

/// The PCs of the list that the files are dealt without: those not heard, once the PCs there have long been short of the ring they could be. A PC heard again counts again.
#[derive(Default)]
pub struct Absent {
    short_since: Option<Instant>,
    given_up: BTreeSet<Id>,
}

impl Absent {
    pub fn contains(&self, id: Id) -> bool {
        self.given_up.contains(&id)
    }

    /// Whether any PC is dealt without now.
    pub fn any(&self) -> bool {
        !self.given_up.is_empty()
    }

    /// The PCs of `listed` given up now.
    pub fn step(
        &mut self,
        now: Instant,
        timing: &Timing,
        peers: &[Peer],
        listed: impl Iterator<Item = Id>,
    ) -> Vec<Id> {
        let there = |id: Id| peers.iter().any(|p| p.id == id);
        self.given_up.retain(|&id| !there(id));
        // what the PCs there could be, with the right files, against what they can be with those they have (a PC that only asks is neither); without a PC people ask from there is no ring to be short of
        let model = model_of(peers);
        let could = plan::largest(
            peers
                .iter()
                .filter(|p| !p.guest && (p.held == 0 || p.model == model))
                .count(),
        );
        let can = plan::ring(&with_files(peers)).map_or(0, |ring| ring.len());
        if could <= can || !peers.iter().any(|p| p.front) {
            self.short_since = None;
            return Vec::new();
        }
        if now.duration_since(*self.short_since.get_or_insert(now)) < timing.away {
            return Vec::new();
        }
        let gone: Vec<Id> = listed
            .filter(|&id| !there(id) && !self.given_up.contains(&id))
            .collect();
        self.given_up.extend(&gone);
        gone
    }
}

/// Whether every member of the plan has its node in a ring that formed.
pub fn complete(peers: &[Peer], plan: &Plan) -> bool {
    !plan.members.is_empty()
        && plan.members.iter().all(|&m| {
            peers
                .iter()
                .any(|p| p.id == m && p.node.epoch == plan.epoch && p.node.phase == Phase::Ready)
        })
}

#[derive(Default)]
pub struct Decider {
    /// The plan in force as last seen, when it was first seen, and when its ring was first complete.
    seen: Plan,
    since: Option<Instant>,
    ready_at: Option<Instant>,
    /// Rings that broke soon after one another, and until when no ring is formed for it.
    failures: u32,
    not_before: Option<Instant>,
    excluded: BTreeMap<Id, Instant>,
    /// The PCs whose node could not read its share once, and until when that counts.
    stumbled: BTreeMap<Id, Instant>,
    /// A ring that could take the place of the one in force, and since when it could.
    better: Option<(Vec<Id>, Instant)>,
    /// Whether a ring was ever complete here, since when no ring at all can be formed, the PCs given files to make one, and those whose copies got nowhere (and until when that counts).
    formed: bool,
    without: Option<Instant>,
    given: BTreeMap<Id, Given>,
    slow: BTreeMap<Id, Instant>,
    /// What happened last, for whoever looks.
    pub why: String,
}

impl Decider {
    /// The ring to form now. None without a PC people ask from among those heard (one that holds files or one that only asks: either reaches node 0 wherever it is): nobody could ask that ring, and its memory is left to
    /// the PCs.
    fn possible(&self, peers: &[Peer], plan: &Plan) -> Option<Vec<Id>> {
        let quiet = |id: Id| peers.iter().any(|p| p.id == id && p.quiet);
        let candidates: Vec<Pc> = with_files(peers)
            .into_iter()
            .filter(|pc| !self.excluded.contains_key(&pc.id) && !quiet(pc.id))
            .map(|pc| Pc {
                place: plan.place_of(pc.id),
                ..pc
            })
            .collect();
        if peers.iter().any(|p| p.front) {
            plan::ring(&candidates)
        } else {
            None
        }
    }

    /// Whether `ring` has stayed the ring to form for `wait`.
    fn held_out(&mut self, ring: &[Id], now: Instant, wait: Duration) -> bool {
        match &self.better {
            Some((seen, since)) if seen == ring => now.duration_since(*since) >= wait,
            _ => {
                self.better = Some((ring.to_vec(), now));
                wait.is_zero()
            }
        }
    }

    /// What every PC keeps up with, deciding or not: since when it knows the ring in force, and whether that ring has formed. One that has to decide from now on (the deciding PC gone) then knows both.
    pub fn watch(&mut self, now: Instant, peers: &[Peer], plan: &Plan) {
        if self.since.is_none() || self.seen != *plan {
            (self.seen, self.since, self.ready_at, self.better) =
                (plan.clone(), Some(now), None, None);
        }
        if complete(peers, plan) {
            self.ready_at.get_or_insert(now);
            self.formed = true;
        }
    }

    /// The files each PC given some is to have for the ring being made.
    pub fn given(&self) -> BTreeMap<Id, u16> {
        self.given.iter().map(|(&id, g)| (id, g.files)).collect()
    }

    /// While no ring at all can be formed, though the PCs there hold between them every file of one: who is to hold what meanwhile, so that one is formed soonest. The PCs of that ring are asked for the files of
    /// their places, the fewest copies that make one; every other keeps what it has and copies nothing, so that those who hold the files give them to these alone. Not before a ring had formed here or PCs were
    /// dealt without: at a first start the PCs come one after another, and the ordinary dealing serves. A PC whose copies get nowhere is passed over where another can take its place.
    /// `wanted`: the ordinary dealing, whose choices are preferred.
    pub fn urgent(
        &mut self,
        now: Instant,
        timing: &Timing,
        peers: &[Peer],
        plan: &Plan,
        dealt_without: bool,
        wanted: &BTreeMap<Id, u16>,
    ) -> Option<BTreeMap<Id, u16>> {
        self.slow.retain(|_, until| *until > now);
        if !plan.members.is_empty() || self.possible(peers, plan).is_some() {
            self.without = None;
            self.given.clear();
            return None;
        }
        let since = *self.without.get_or_insert(now);
        if !(self.formed || dealt_without) || now.duration_since(since) < timing.rescue {
            // a choice made before counts no longer: its time to get further would run on with nobody watching
            self.given.clear();
            return None;
        }
        let model = model_of(peers);
        let there: Vec<&Peer> = peers
            .iter()
            .filter(|p| !p.guest && (p.held == 0 || p.model == model))
            .collect();
        let files = there.iter().fold(0, |all, p| all | p.held);
        let asked_from = peers.iter().any(|p| p.front);
        // one silent for some seconds is not chosen, but what was chosen is not undone for it: under load a supervisor is not heard for a while and is there all the same (PERF-352)
        let candidates: Vec<Pc> = there
            .iter()
            .filter(|p| !p.quiet && !self.excluded.contains_key(&p.id))
            .map(|p| Pc {
                id: p.id,
                held: p.held,
                front: p.front,
                place: None,
                wanted: wanted.get(&p.id).copied().unwrap_or(0),
            })
            .collect();
        let mut again = self.given.is_empty() || files != u16::MAX || !asked_from;
        for (id, given) in &mut self.given {
            let Some(p) = there
                .iter()
                .find(|p| p.id == *id && !self.excluded.contains_key(id))
            else {
                again = true;
                continue;
            };
            if given.advance.step(p.held, p.copying) || p.held & given.files == given.files {
                given.moved = now;
            } else if now.duration_since(given.moved) >= timing.stuck {
                self.slow.insert(*id, now + timing.exclude);
                again = true;
            }
        }
        if again {
            let way = if asked_from {
                plan::nearest(&candidates, files, &|id| self.slow.contains_key(&id))
            } else {
                None
            };
            let mut before = std::mem::take(&mut self.given);
            for (id, files) in way.map(|(_, given)| given).unwrap_or_default() {
                // one chosen again keeps how far it had got, and is given its time anew
                let advance = before.remove(&id).map(|g| g.advance).unwrap_or_default();
                self.given.insert(
                    id,
                    Given {
                        files,
                        advance,
                        moved: now,
                    },
                );
            }
        }
        if self.given.is_empty() {
            return None;
        }
        Some(
            peers
                .iter()
                .filter(|p| !p.guest)
                .map(|p| (p.id, p.held | self.given.get(&p.id).map_or(0, |g| g.files)))
                .collect(),
        )
    }

    /// The plan that is to replace the one in force, if any.
    pub fn step(
        &mut self,
        now: Instant,
        timing: &Timing,
        peers: &[Peer],
        plan: &Plan,
        base_port: u16,
    ) -> Option<Plan> {
        self.watch(now, peers, plan);
        self.excluded.retain(|_, until| *until > now);
        self.stumbled.retain(|_, until| *until > now);
        let age = now.duration_since(self.since.expect("set above"));
        let next = |members: Vec<Id>| {
            Some(Plan {
                epoch: plan.epoch + 1,
                members,
                base_port,
            })
        };
        if plan.members.is_empty() {
            if self.not_before.is_some_and(|t| now < t) {
                return None;
            }
            let Some(ring) = self.possible(peers, plan) else {
                self.better = None;
                return None;
            };
            if !self.held_out(&ring, now, timing.settle) {
                return None;
            }
            self.why = format!("a ring of {} can be formed", ring.len());
            return next(ring);
        }
        // why the ring in force cannot stay; whether a PC of it is gone, or is to be left out of the next
        let (mut broken, mut gone, mut left_out) = (None, false, false);
        for &member in &plan.members {
            let Some(p) = peers.iter().find(|p| p.id == member) else {
                broken = Some(format!("PC {member:016x} of the ring is not heard"));
                gone = true;
                continue;
            };
            let at_work = p.node.epoch == plan.epoch && p.node.phase != Phase::Idle;
            if at_work && p.node.phase == Phase::CannotLoad {
                // once may be a passing thing (a number of the network taken, memory short for a moment): the ring is formed again, and the second time the PC is left out. The PC people ask from too: they reach a
                // ring without it through its supervisor
                if self.stumbled.insert(member, now + timing.exclude).is_some() {
                    self.excluded.insert(member, now + timing.exclude);
                    left_out = true;
                }
                broken = Some(format!(
                    "PC {member:016x} could not read its share: {}",
                    p.node.why
                ));
            } else if at_work && p.node.phase == Phase::Ended {
                broken.get_or_insert(format!(
                    "the node of PC {member:016x} ended: {}",
                    p.node.why
                ));
            } else if !at_work && age > timing.adopt {
                broken.get_or_insert(format!("PC {member:016x} did not take its place"));
            }
        }
        let complete = complete(peers, plan);
        if complete {
            self.stumbled.retain(|id, _| !plan.members.contains(id));
            if self
                .ready_at
                .is_some_and(|t| now.duration_since(t) >= timing.steady)
            {
                self.failures = 0;
            }
        } else if broken.is_none() && self.ready_at.is_none() && age > timing.form {
            broken = Some("the ring did not form in time".to_string());
        }
        if let Some(why) = broken {
            let stood = self
                .ready_at
                .is_some_and(|t| now.duration_since(t) >= timing.steady);
            // a PC left out, or gone from a ring that had formed, makes another ring, tried at once; the same trouble again and again is given longer each time
            let another = left_out || (gone && self.ready_at.is_some());
            self.failures = if stood || another {
                0
            } else {
                self.failures + 1
            };
            let wait = Duration::from_secs(if self.failures == 0 {
                0
            } else {
                (1 << self.failures.min(6)).min(60)
            });
            self.not_before = Some(now + wait);
            self.why = why;
            let ring = if wait.is_zero() {
                self.possible(peers, plan)
            } else {
                None
            };
            return next(ring.unwrap_or_default());
        }
        if !complete {
            return None;
        }
        // a larger ring, or one whose node 0 is where people ask, when nobody is asking
        let ring = self.possible(peers, plan).unwrap_or_default();
        let front = |id: Id| peers.iter().any(|p| p.id == id && p.front);
        let better = ring.len() > plan.members.len()
            || (!front(plan.members[0]) && ring.first().is_some_and(|&first| front(first)));
        if !better || peers.iter().any(|p| p.front && p.busy) {
            self.better = None;
            return None;
        }
        if !self.held_out(&ring, now, timing.idle.max(timing.settle)) {
            return None;
        }
        self.why = format!(
            "a ring of {} can replace the ring of {} while nobody asks",
            ring.len(),
            plan.members.len()
        );
        next(ring)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supervisor::plan::holdings;

    fn s(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    /// PCs that hold what a list of `count` is dealt, the first one the PC people ask from.
    fn office(count: usize) -> Vec<Peer> {
        let mut pcs: Vec<Pc> = (0..count)
            .map(|i| Pc {
                id: 10 + i as Id,
                held: 0,
                front: i == 0,
                place: None,
                wanted: 0,
            })
            .collect();
        let wanted = holdings(&pcs);
        for pc in &mut pcs {
            pc.held = wanted[&pc.id];
        }
        pcs.iter()
            .map(|pc| Peer {
                id: pc.id,
                held: pc.held,
                model: Some(1),
                front: pc.front,
                guest: false,
                busy: false,
                quiet: false,
                copying: None,
                node: NodeState::default(),
            })
            .collect()
    }

    /// A PC that only asks (`--guest`).
    fn guest(id: Id) -> Peer {
        Peer {
            id,
            held: 0,
            model: None,
            front: true,
            guest: true,
            busy: false,
            quiet: false,
            copying: None,
            node: NodeState::default(),
        }
    }

    #[test]
    fn a_pc_that_only_asks_has_a_ring_formed_and_takes_no_part_in_it() {
        let (timing, start) = (Timing::default(), Instant::now());
        let mut pcs = office(4);
        pcs[0].front = false;
        // nobody asks: no ring
        let mut d = Decider::default();
        assert_eq!(d.step(start, &timing, &pcs, &Plan::default(), 1), None);
        assert_eq!(
            d.step(start + s(6), &timing, &pcs, &Plan::default(), 1),
            None
        );
        // a PC that only asks comes: the four form a ring without it
        pcs.push(guest(1));
        assert_eq!(
            d.step(start + s(7), &timing, &pcs, &Plan::default(), 1),
            None
        );
        let ring = d
            .step(start + s(13), &timing, &pcs, &Plan::default(), 1)
            .expect("a ring");
        assert!(
            ring.members.len() == 4 && !ring.members.contains(&1),
            "{ring:?}"
        );
        // while it asks, the ring is not replaced by a larger one
        at(&mut pcs, &ring, Phase::Ready);
        let more = office(8).into_iter().skip(4).map(|p| Peer {
            id: p.id + 100,
            front: false,
            ..p
        });
        pcs.extend(more);
        pcs[4].busy = true;
        for t in [20, 200, 400] {
            assert_eq!(d.step(start + s(t), &timing, &pcs, &ring, 1), None, "{t}");
        }
        // where files must be copied first, it is given none, and it does not count among the PCs that could hold them
        let (mut d, mut pcs, none, pair) = a_pair_gone(&timing, start);
        pcs.push(guest(1));
        assert_eq!(
            d.urgent(
                start + s(100),
                &timing,
                &pcs,
                &none,
                false,
                &BTreeMap::new()
            ),
            None
        );
        let asked = d
            .urgent(
                start + s(116),
                &timing,
                &pcs,
                &none,
                false,
                &BTreeMap::new(),
            )
            .expect("copies");
        assert!(!asked.contains_key(&1));
        let copying = asked_to_copy(&pcs[..pcs.len() - 1], &asked);
        assert!(copying.len() == 1 && copying[0].1 == pair, "{copying:?}");
        let mut absent = Absent::default();
        let all: Vec<Id> = pcs.iter().map(|p| p.id).collect();
        let mut three = office(3);
        three.push(guest(1));
        for t in [0, 500] {
            assert_eq!(
                absent.step(start + s(t), &timing, &three, all.iter().copied()),
                Vec::<Id>::new(),
                "three PCs and one that only asks are a ring of two, as they are"
            );
        }
    }

    /// Every member of the plan takes its place and reaches `phase`.
    fn at(peers: &mut [Peer], plan: &Plan, phase: Phase) {
        for p in peers.iter_mut() {
            p.node = if plan.place_of(p.id).is_some() {
                NodeState {
                    stats: None,
                    epoch: plan.epoch,
                    phase,
                    why: String::new(),
                }
            } else {
                NodeState::default()
            };
        }
    }

    #[test]
    fn a_ring_forms_breaks_shrinks_and_grows_back() {
        let (timing, start) = (Timing::default(), Instant::now());
        let (mut d, mut pcs, none) = (Decider::default(), office(16), Plan::default());
        assert_eq!(
            d.step(start, &timing, &pcs, &none, 1),
            None,
            "not before the PCs have been there a while"
        );
        let first = d
            .step(start + s(6), &timing, &pcs, &none, 1)
            .expect("a ring");
        assert_eq!(
            (first.epoch, first.members.len(), first.members[0]),
            (1, 16, 10)
        );
        at(&mut pcs, &first, Phase::Loading);
        assert_eq!(d.step(start + s(7), &timing, &pcs, &first, 1), None);
        at(&mut pcs, &first, Phase::Ready);
        assert_eq!(d.step(start + s(8), &timing, &pcs, &first, 1), None);
        // long after: one PC is not heard any more; the ring of 8 takes over at once
        let gone = pcs.remove(5);
        let second = d
            .step(start + s(500), &timing, &pcs, &first, 1)
            .expect("a smaller ring");
        assert_eq!(
            (second.epoch, second.members.len(), second.members[0]),
            (2, 8, 10)
        );
        assert!(!second.members.contains(&gone.id));
        assert!(d.why.contains("not heard"), "{}", d.why);
        at(&mut pcs, &second, Phase::Ready);
        assert_eq!(d.step(start + s(501), &timing, &pcs, &second, 1), None);
        // it comes back while somebody asks: nothing changes; then nobody asks for a while: the ring of 16 again
        pcs.insert(5, gone);
        pcs[5].node = NodeState::default();
        pcs[0].busy = true;
        assert_eq!(d.step(start + s(600), &timing, &pcs, &second, 1), None);
        assert_eq!(d.step(start + s(900), &timing, &pcs, &second, 1), None);
        pcs[0].busy = false;
        assert_eq!(d.step(start + s(901), &timing, &pcs, &second, 1), None);
        let third = d
            .step(start + s(962), &timing, &pcs, &second, 1)
            .expect("the ring of 16 again");
        assert_eq!((third.epoch, third.members.len()), (3, 16));
    }

    #[test]
    fn a_node_that_ends_has_the_ring_formed_again() {
        let (timing, start) = (Timing::default(), Instant::now());
        let (mut d, mut pcs) = (Decider::default(), office(4));
        let first = Plan {
            epoch: 7,
            members: pcs.iter().map(|p| p.id).collect(),
            base_port: 1,
        };
        at(&mut pcs, &first, Phase::Ready);
        assert_eq!(d.step(start, &timing, &pcs, &first, 1), None);
        pcs[2].node = NodeState {
            stats: None,
            epoch: 7,
            phase: Phase::Ended,
            why: "a link failed".into(),
        };
        let second = d
            .step(start + s(100), &timing, &pcs, &first, 1)
            .expect("again");
        assert_eq!((second.epoch, second.members.len()), (8, 4));
        // it ends again at once: a wait before the next try, and a longer one after that
        at(&mut pcs, &second, Phase::Loading);
        assert_eq!(d.step(start + s(101), &timing, &pcs, &second, 1), None);
        pcs[1].node = NodeState {
            stats: None,
            epoch: 8,
            phase: Phase::Ended,
            why: "again".into(),
        };
        let stopped = d
            .step(start + s(102), &timing, &pcs, &second, 1)
            .expect("stopped");
        assert_eq!((stopped.epoch, stopped.members.len()), (9, 0));
        at(&mut pcs, &stopped, Phase::Idle);
        assert_eq!(d.step(start + s(103), &timing, &pcs, &stopped, 1), None);
        assert_eq!(
            d.step(start + s(105), &timing, &pcs, &stopped, 1),
            None,
            "listed again from here"
        );
        assert_eq!(
            d.step(start + s(111), &timing, &pcs, &stopped, 1)
                .expect("a third try")
                .members
                .len(),
            4
        );
    }

    #[test]
    fn a_pc_that_cannot_read_its_share_twice_is_left_out() {
        let (timing, start) = (Timing::default(), Instant::now());
        let (mut d, mut pcs) = (Decider::default(), office(8));
        let first = Plan {
            epoch: 1,
            members: pcs.iter().map(|p| p.id).collect(),
            base_port: 1,
        };
        at(&mut pcs, &first, Phase::Loading);
        assert_eq!(d.step(start, &timing, &pcs, &first, 1), None);
        let bad = pcs[3].id;
        pcs[3].node = NodeState {
            stats: None,
            epoch: 1,
            phase: Phase::CannotLoad,
            why: "memory".into(),
        };
        let stopped = d
            .step(start + s(1), &timing, &pcs, &first, 1)
            .expect("stopped, to be tried again");
        assert!(stopped.members.is_empty());
        at(&mut pcs, &stopped, Phase::Idle);
        assert_eq!(d.step(start + s(4), &timing, &pcs, &stopped, 1), None);
        let again = d
            .step(start + s(10), &timing, &pcs, &stopped, 1)
            .expect("with it");
        assert!(again.members.len() == 8 && again.members.contains(&bad));
        at(&mut pcs, &again, Phase::Loading);
        pcs[3].node = NodeState {
            stats: None,
            epoch: again.epoch,
            phase: Phase::CannotLoad,
            why: "memory".into(),
        };
        let without = d
            .step(start + s(11), &timing, &pcs, &again, 1)
            .expect("without it, at once");
        assert!(
            without.members.len() == 4 && !without.members.contains(&bad),
            "{without:?}"
        );
    }

    #[test]
    fn a_member_that_never_takes_its_place_and_a_ring_that_never_forms_are_given_up() {
        let (timing, start) = (Timing::default(), Instant::now());
        for (phase, wait, word) in [
            (Phase::Idle, 21, "take its place"),
            (Phase::Joining, 601, "in time"),
        ] {
            let (mut d, mut pcs) = (Decider::default(), office(4));
            let plan = Plan {
                epoch: 1,
                members: pcs.iter().map(|p| p.id).collect(),
                base_port: 1,
            };
            at(&mut pcs, &plan, Phase::Joining);
            pcs[2].node = NodeState {
                stats: None,
                epoch: 1,
                phase,
                why: String::new(),
            };
            assert_eq!(d.step(start, &timing, &pcs, &plan, 1), None);
            assert_eq!(d.step(start + s(wait - 2), &timing, &pcs, &plan, 1), None);
            assert!(d.step(start + s(wait), &timing, &pcs, &plan, 1).is_some());
            assert!(d.why.contains(word), "{}", d.why);
        }
    }

    #[test]
    fn pcs_lost_one_after_another_make_no_wait_and_there_is_no_ring_without_where_people_ask() {
        let (timing, start) = (Timing::default(), Instant::now());
        let (mut d, mut pcs) = (Decider::default(), office(16));
        let mut plan = Plan {
            epoch: 1,
            members: pcs.iter().map(|p| p.id).collect(),
            base_port: 1,
        };
        // each ring stands a moment only, then a PC of it is gone: the next one at once
        let mut lost_files = Vec::new();
        for t in [0, 10] {
            at(&mut pcs, &plan, Phase::Ready);
            assert_eq!(d.step(start + s(t), &timing, &pcs, &plan, 1), None);
            // never both of a pair: those two hold the same files
            let (gone, files) = pcs
                .iter()
                .rev()
                .find(|p| !p.front && plan.members.contains(&p.id) && !lost_files.contains(&p.held))
                .map(|p| (p.id, p.held))
                .expect("one");
            lost_files.push(files);
            pcs.retain(|p| p.id != gone);
            plan = d
                .step(start + s(t + 2), &timing, &pcs, &plan, 1)
                .expect("at once");
            assert!(
                !plan.members.is_empty() && !plan.members.contains(&gone),
                "{plan:?}"
            );
        }
        // the PC people ask from is gone: the ring is stopped and none is formed for the others
        at(&mut pcs, &plan, Phase::Ready);
        assert_eq!(d.step(start + s(100), &timing, &pcs, &plan, 1), None);
        pcs.retain(|p| !p.front);
        let none = d
            .step(start + s(110), &timing, &pcs, &plan, 1)
            .expect("stopped");
        assert!(none.members.is_empty());
        at(&mut pcs, &none, Phase::Idle);
        assert_eq!(d.step(start + s(111), &timing, &pcs, &none, 1), None);
        assert_eq!(d.step(start + s(200), &timing, &pcs, &none, 1), None);
    }

    #[test]
    fn where_people_ask_is_tried_again_when_it_cannot_read_its_share() {
        let (timing, start) = (Timing::default(), Instant::now());
        let (mut d, mut pcs) = (Decider::default(), office(4));
        let first = Plan {
            epoch: 1,
            members: pcs.iter().map(|p| p.id).collect(),
            base_port: 1,
        };
        at(&mut pcs, &first, Phase::Loading);
        assert_eq!(d.step(start, &timing, &pcs, &first, 1), None);
        pcs[0].node = NodeState {
            stats: None,
            epoch: 1,
            phase: Phase::CannotLoad,
            why: "memory".into(),
        };
        let stopped = d
            .step(start + s(1), &timing, &pcs, &first, 1)
            .expect("stopped");
        assert!(
            stopped.members.is_empty() && d.why.contains("could not read"),
            "{}",
            d.why
        );
        at(&mut pcs, &stopped, Phase::Idle);
        assert_eq!(d.step(start + s(2), &timing, &pcs, &stopped, 1), None);
        assert_eq!(
            d.step(start + s(4), &timing, &pcs, &stopped, 1),
            None,
            "listed again from here"
        );
        assert_eq!(
            d.step(start + s(10), &timing, &pcs, &stopped, 1)
                .expect("again, with it")
                .members
                .len(),
            4
        );
    }

    #[test]
    fn nodes_that_end_before_their_silent_partner_counts_as_gone_make_the_ring_without_it() {
        let (timing, start) = (Timing::default(), Instant::now());
        let (mut d, mut pcs) = (Decider::default(), office(16));
        let plan = Plan {
            epoch: 1,
            members: pcs.iter().map(|p| p.id).collect(),
            base_port: 1,
        };
        at(&mut pcs, &plan, Phase::Ready);
        assert_eq!(d.step(start, &timing, &pcs, &plan, 1), None);
        let silent = pcs[5].id;
        pcs[5].quiet = true;
        for p in pcs.iter_mut().filter(|p| p.id != silent) {
            p.node.phase = Phase::Ended;
        }
        let next = d
            .step(start + s(100), &timing, &pcs, &plan, 1)
            .expect("at once");
        assert!(
            next.members.len() == 8 && !next.members.contains(&silent),
            "{next:?}"
        );
    }

    #[test]
    fn two_pcs_gone_a_moment_apart_make_no_ring_with_one_of_them() {
        let (timing, start) = (Timing::default(), Instant::now());
        let (mut d, mut pcs) = (Decider::default(), office(16));
        let plan = Plan {
            epoch: 1,
            members: pcs.iter().map(|p| p.id).collect(),
            base_port: 1,
        };
        at(&mut pcs, &plan, Phase::Ready);
        assert_eq!(d.step(start, &timing, &pcs, &plan, 1), None);
        let (first, second) = (
            pcs[3].id,
            pcs.iter()
                .find(|p| !p.front && p.id != pcs[3].id && p.held != pcs[3].held)
                .expect("another")
                .id,
        );
        pcs.retain(|p| p.id != first);
        pcs.iter_mut()
            .find(|p| p.id == second)
            .expect("there still")
            .quiet = true;
        let next = d
            .step(start + s(100), &timing, &pcs, &plan, 1)
            .expect("at once");
        assert!(
            next.members.len() == 8 && !next.members.contains(&second),
            "{next:?}"
        );
    }

    #[test]
    fn a_pc_that_has_to_decide_from_now_on_knows_the_ring_had_formed() {
        let (timing, start) = (Timing::default(), Instant::now());
        let (mut d, mut pcs) = (Decider::default(), office(16));
        let plan = Plan {
            epoch: 4,
            members: pcs.iter().map(|p| p.id).collect(),
            base_port: 1,
        };
        at(&mut pcs, &plan, Phase::Ready);
        d.watch(start, &pcs, &plan);
        pcs.retain(|p| p.id != plan.members[1]);
        let next = d
            .step(start + s(100), &timing, &pcs, &plan, 1)
            .expect("at once");
        assert_eq!(next.members.len(), 8);
    }

    #[test]
    fn pcs_long_gone_are_dealt_without_only_when_the_ring_is_short_for_it() {
        let (timing, start) = (Timing::default(), Instant::now());
        let all: Vec<Id> = office(17).iter().map(|p| p.id).collect();
        let mut absent = Absent::default();
        let mut step =
            |at: u64, pcs: &[Peer]| absent.step(start + s(at), &timing, pcs, all.iter().copied());
        // of 17, one lost whose files a spare also holds: the ring of 16 is there still
        let mut pcs = office(17);
        let twice = pcs
            .iter()
            .find(|p| !p.front && pcs.iter().filter(|q| q.held == p.held).count() == 3)
            .expect("the set with the spare")
            .clone();
        pcs.retain(|p| p.id != twice.id);
        assert_eq!(step(0, &pcs), Vec::<Id>::new());
        assert_eq!(step(500, &pcs), Vec::<Id>::new());
        // one lost whose files no spare holds: 16 PCs that are a ring of 8 only. After a while the files are dealt among them
        let mut pcs = office(17);
        let once = pcs
            .iter()
            .find(|p| !p.front && pcs.iter().filter(|q| q.held == p.held).count() == 2)
            .expect("a pair")
            .clone();
        pcs.retain(|p| p.id != once.id);
        assert_eq!(step(600, &pcs), Vec::<Id>::new());
        assert_eq!(step(600 + 59, &pcs), Vec::<Id>::new());
        assert_eq!(step(600 + 61, &pcs), vec![once.id]);
        assert_eq!(step(600 + 62, &pcs), Vec::<Id>::new(), "once");
        // of 16, one lost: 15 can be a ring of 8 and are one: it is waited for
        let mut absent = Absent::default();
        let mut pcs = office(16);
        pcs.remove(3);
        for at in [0, 500] {
            assert_eq!(
                absent.step(start + s(at), &timing, &pcs, all.iter().take(16).copied()),
                Vec::<Id>::new()
            );
        }
        // without the PC people ask from nothing is dealt anew
        let mut pcs = office(17);
        pcs.retain(|p| !p.front && p.held != once.held);
        for at in [0, 500] {
            assert_eq!(
                absent.step(start + s(at), &timing, &pcs, all.iter().copied()),
                Vec::<Id>::new()
            );
        }
    }

    /// A ring of sixteen that stood, its first PC holding every file; then both PCs of a pair are gone, and the other PC of place 0 too (with it there, it would be node 0 and the first PC would take the pair's place),
    /// and no ring can be formed. Returns the decider, the PCs left, the empty plan and the files only the first has.
    fn a_pair_gone(timing: &Timing, start: Instant) -> (Decider, Vec<Peer>, Plan, u16) {
        let (mut d, mut pcs) = (Decider::default(), office(16));
        pcs[0].held = u16::MAX;
        let plan = Plan {
            epoch: 1,
            members: pcs.iter().map(|p| p.id).collect(),
            base_port: 1,
        };
        at(&mut pcs, &plan, Phase::Ready);
        assert_eq!(d.step(start, timing, &pcs, &plan, 1), None);
        let pair = pcs[5].held;
        pcs.retain(|p| p.front || (p.held != pair && p.held != plan::needs(0, 8)));
        assert_eq!(pcs.len(), 13);
        let none = d
            .step(start + s(100), timing, &pcs, &plan, 1)
            .expect("stopped");
        assert!(none.members.is_empty(), "{none:?}");
        at(&mut pcs, &none, Phase::Idle);
        (d, pcs, none, pair)
    }

    /// The PCs asked for files they lack, and which.
    fn asked_to_copy(pcs: &[Peer], asked: &BTreeMap<Id, u16>) -> Vec<(Id, u16)> {
        pcs.iter()
            .filter_map(|p| Some((p.id, asked[&p.id] & !p.held)).filter(|&(_, lacks)| lacks != 0))
            .collect()
    }

    #[test]
    fn a_pair_gone_has_its_files_copied_first_and_to_one_pc_only() {
        let (timing, start) = (Timing::default(), Instant::now());
        let (mut d, mut pcs, none, pair) = a_pair_gone(&timing, start);
        // the ordinary dealing would have others copy too
        let wanted: BTreeMap<Id, u16> = pcs.iter().map(|p| (p.id, 0x000f)).collect();
        assert_eq!(
            d.urgent(start + s(100), &timing, &pcs, &none, false, &wanted),
            None,
            "a PC that only blinked"
        );
        let asked = d
            .urgent(start + s(116), &timing, &pcs, &none, false, &wanted)
            .expect("copies");
        let copying = asked_to_copy(&pcs, &asked);
        assert_eq!(copying.len(), 1, "{copying:?}");
        assert_eq!(copying[0].1, pair);
        // the PC that has the files is not heard for a moment: nothing is undone
        pcs[0].quiet = true;
        assert_eq!(
            d.urgent(start + s(117), &timing, &pcs, &none, false, &wanted)
                .as_ref(),
            Some(&asked)
        );
        pcs[0].quiet = false;
        // while it gets further the choice stays, however long it takes
        let at_work = pcs.iter().position(|p| p.id == copying[0].0).unwrap();
        for n in 1..20 {
            pcs[at_work].copying = Some((10, n << 20));
            assert_eq!(
                d.urgent(
                    start + s(116 + 60 * n),
                    &timing,
                    &pcs,
                    &none,
                    false,
                    &wanted
                )
                .as_ref(),
                Some(&asked)
            );
        }
        // the files arrive: the ring of eight is formed, and nothing is urgent any more
        pcs[at_work].held |= pair;
        pcs[at_work].copying = None;
        assert_eq!(d.step(start + s(2000), &timing, &pcs, &none, 1), None);
        assert_eq!(
            d.urgent(start + s(2000), &timing, &pcs, &none, false, &wanted),
            None
        );
        assert_eq!(
            d.step(start + s(2006), &timing, &pcs, &none, 1)
                .expect("a ring")
                .members
                .len(),
            8
        );
    }

    #[test]
    fn a_pc_whose_copies_get_nowhere_is_passed_over() {
        let (timing, start) = (Timing::default(), Instant::now());
        let (mut d, mut pcs, none, pair) = a_pair_gone(&timing, start);
        let wanted = BTreeMap::new();
        assert_eq!(
            d.urgent(start + s(100), &timing, &pcs, &none, false, &wanted),
            None
        );
        let first = asked_to_copy(
            &pcs,
            &d.urgent(start + s(116), &timing, &pcs, &none, false, &wanted)
                .expect("copies"),
        )[0]
        .0;
        // it begins, breaks off, begins again and breaks off at the same place: that is no further
        let at_work = pcs.iter().position(|p| p.id == first).unwrap();
        for (t, done) in [
            (120, Some((10, 500))),
            (150, None),
            (180, Some((10, 400))),
            (205, Some((10, 500))),
        ] {
            pcs[at_work].copying = done;
            assert_eq!(
                asked_to_copy(
                    &pcs,
                    &d.urgent(start + s(t), &timing, &pcs, &none, false, &wanted)
                        .unwrap()
                )[0]
                .0,
                first,
                "{t}"
            );
        }
        let after = asked_to_copy(
            &pcs,
            &d.urgent(start + s(211), &timing, &pcs, &none, false, &wanted)
                .expect("another"),
        );
        assert!(
            after.len() == 1 && after[0].0 != first && after[0].1 == pair,
            "{after:?}"
        );
    }

    #[test]
    fn nothing_is_urgent_at_a_first_start_or_when_files_are_nowhere() {
        let (timing, start) = (Timing::default(), Instant::now());
        // the first start of an office: one PC with every file, fifteen with none yet
        let mut pcs = office(16);
        for p in pcs.iter_mut() {
            p.held = if p.front { u16::MAX } else { 0 };
        }
        let (mut d, none, wanted) = (Decider::default(), Plan::default(), BTreeMap::new());
        for t in [0, 100, 1000] {
            assert_eq!(
                d.urgent(start + s(t), &timing, &pcs, &none, false, &wanted),
                None
            );
        }
        // unless PCs were given up
        let asked = d
            .urgent(start + s(1001), &timing, &pcs, &none, true, &wanted)
            .expect("copies");
        // and while none is given up again nothing is urgent, and no time runs against the PC that was chosen
        assert_eq!(
            d.urgent(start + s(1002), &timing, &pcs, &none, false, &wanted),
            None
        );
        assert_eq!(
            d.urgent(start + s(5000), &timing, &pcs, &none, true, &wanted),
            Some(asked)
        );
        // files that no PC there holds: nothing to copy, and they are named
        let (mut d, mut pcs, none, pair) = a_pair_gone(&timing, start);
        pcs[0].held &= !pair;
        assert_eq!(missing(&pcs), pair);
        for t in [100, 200] {
            assert_eq!(
                d.urgent(start + s(t), &timing, &pcs, &none, true, &wanted),
                None
            );
        }
    }

    #[test]
    fn files_of_another_model_do_not_join() {
        let mut pcs = office(4);
        pcs[2].model = Some(2);
        assert_eq!(model_of(&pcs), Some(1));
        let (timing, start) = (Timing::default(), Instant::now());
        let mut d = Decider::default();
        assert_eq!(d.step(start, &timing, &pcs, &Plan::default(), 1), None);
        assert_eq!(
            d.step(start + s(6), &timing, &pcs, &Plan::default(), 1)
                .expect("a ring")
                .members
                .len(),
            2
        );
    }
}
