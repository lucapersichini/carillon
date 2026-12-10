//! Which ring the PCs that are there can form, and which files each PC should hold (roadmap R2, R3.2, R5). Files are those of a ring of 16 (`qwen36-ring-bundle --nodes 16`): a node of a ring of 16, 8, 4 or 2
//! makes its share from one, two, four or eight of them (PERF-349). What a PC holds is a mask of them.
use std::collections::BTreeMap;

/// The files of a ring of this many nodes are what the PCs hold.
pub const FILES: usize = 16;
/// The sizes of a ring, the largest first. A ring has 2 PCs at least (the owner's minimum).
pub const SIZES: [usize; 4] = [16, 8, 4, 2];

/// A PC's name among the supervisors: random, made once and kept in its folder.
pub type Id = u64;

/// The files that make up the share of place `place` of a ring of `nodes` (a divisor of 16).
pub fn needs(place: usize, nodes: usize) -> u16 {
    let each = FILES / nodes;
    (((1_u32 << each) - 1) << (place * each)) as u16
}

/// A PC as the planner sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pc {
    pub id: Id,
    /// The files it holds.
    pub held: u16,
    /// People ask the ring from this PC: node 0 is best here, where its requests take no way through another PC's supervisor (`talk`).
    pub front: bool,
    /// Its place in the ring under way, if any: kept where it can be.
    pub place: Option<usize>,
    /// The files it was last asked to hold (0: none yet): asked of it again where that still fits.
    pub wanted: u16,
}

/// The largest ring that `pcs` PCs could form with the right files (0: fewer than two).
pub fn largest(pcs: usize) -> usize {
    SIZES.into_iter().find(|&size| size <= pcs).unwrap_or(0)
}

/// Gives every place of `places` a PC of `free` that holds its files, one place a PC, or nothing (augmenting paths).
fn match_places(places: &[usize], nodes: usize, free: &[Pc]) -> Option<Vec<(usize, Id)>> {
    fn take(
        place: usize,
        nodes: usize,
        free: &[Pc],
        owner: &mut [Option<usize>],
        tried: &mut [bool],
    ) -> bool {
        let mut order: Vec<usize> = (0..free.len())
            .filter(|&i| free[i].held & needs(place, nodes) == needs(place, nodes))
            .collect();
        // the PC that has the place now first, then those that have none (so that a place changes hands only when it must)
        order.sort_by_key(|&i| {
            (
                free[i].place != Some(place),
                free[i].place.is_some(),
                free[i].id,
            )
        });
        for i in order {
            if std::mem::replace(&mut tried[i], true) {
                continue;
            }
            if owner[i].is_none_or(|other| take(other, nodes, free, owner, tried)) {
                owner[i] = Some(place);
                return true;
            }
        }
        false
    }
    let mut owner = vec![None; free.len()];
    for &place in places {
        if !take(place, nodes, free, &mut owner, &mut vec![false; free.len()]) {
            return None;
        }
    }
    Some(
        owner
            .iter()
            .enumerate()
            .filter_map(|(i, place)| place.map(|p| (p, free[i].id)))
            .collect(),
    )
}

/// The ring of exactly `nodes` the PCs can form: who has each place. Where one of the PCs is one people ask from, place 0 is on such a PC if it can be; else anywhere, and the requests reach it through the supervisor of
/// its PC (`talk`).
pub fn ring_of(pcs: &[Pc], nodes: usize) -> Option<Vec<Id>> {
    if pcs.len() < nodes {
        return None;
    }
    let seats = |found: Vec<(usize, Id)>| {
        let mut ring = vec![0; nodes];
        for (place, id) in found {
            ring[place] = id;
        }
        ring
    };
    let mut fronts: Vec<&Pc> = pcs
        .iter()
        .filter(|pc| pc.front && pc.held & needs(0, nodes) == needs(0, nodes))
        .collect();
    fronts.sort_by_key(|pc| (pc.place != Some(0), pc.id));
    for front in fronts {
        let others: Vec<Pc> = pcs.iter().filter(|pc| pc.id != front.id).copied().collect();
        if let Some(mut found) = match_places(&(1..nodes).collect::<Vec<_>>(), nodes, &others) {
            found.push((0, front.id));
            return Some(seats(found));
        }
    }
    match_places(&(0..nodes).collect::<Vec<_>>(), nodes, pcs).map(seats)
}

/// The largest ring the PCs can form with the files they hold.
pub fn ring(pcs: &[Pc]) -> Option<Vec<Id>> {
    SIZES.into_iter().find_map(|nodes| ring_of(pcs, nodes))
}

/// Which column each row takes, one column a row, so that the costs add up to the least (no more rows than columns; the Hungarian method).
fn cheapest(cost: &[Vec<i64>]) -> Vec<usize> {
    let (rows, columns) = (cost.len(), cost.first().map_or(0, Vec::len));
    // rows and columns are counted from 1: 0 stands for none
    let (mut row_value, mut column_value) = (vec![0; rows + 1], vec![0; columns + 1]);
    let (mut row_of, mut before) = (vec![0; columns + 1], vec![0; columns + 1]);
    for row in 1..=rows {
        row_of[0] = row;
        let (mut at, mut least, mut seen) =
            (0, vec![i64::MAX; columns + 1], vec![false; columns + 1]);
        while row_of[at] != 0 {
            seen[at] = true;
            let here = row_of[at];
            let (mut step, mut next) = (i64::MAX, 0);
            for column in 1..=columns {
                if seen[column] {
                    continue;
                }
                let value = cost[here - 1][column - 1] - row_value[here] - column_value[column];
                if value < least[column] {
                    (least[column], before[column]) = (value, at);
                }
                if least[column] < step {
                    (step, next) = (least[column], column);
                }
            }
            for column in 0..=columns {
                if seen[column] {
                    row_value[row_of[column]] += step;
                    column_value[column] -= step;
                } else {
                    least[column] -= step;
                }
            }
            at = next;
        }
        while at != 0 {
            row_of[at] = row_of[before[at]];
            at = before[at];
        }
    }
    let mut taken = vec![0; rows];
    for column in 1..=columns {
        if row_of[column] != 0 {
            taken[row_of[column] - 1] = column - 1;
        }
    }
    taken
}

/// The way to a ring where none can be formed with what each PC holds: the ring that takes the fewest files copied (of those that take as few, the largest), and for each PC of it that lacks files, the files of its
/// place. `there`: the files that can be had from somebody; nothing unless that is all of them. Where a PC people ask from is among `pcs`, place 0 is on one where that takes no more copies. A PC of `slow` is given
/// files only where no other can take its place; one asked for files before (`wanted`) is preferred for them.
pub fn nearest(
    pcs: &[Pc],
    there: u16,
    slow: &dyn Fn(Id) -> bool,
) -> Option<(usize, BTreeMap<Id, u16>)> {
    // what a file to be copied counts; far more for a PC that is slow; and, less than a file, node 0 on a PC nobody asks from (the requests take a way through another PC)
    const FILE: i64 = 100;
    const SLOW: i64 = 1_000_000;
    const ELSEWHERE: i64 = 50;
    if there != u16::MAX {
        return None;
    }
    let fronted = pcs.iter().any(|pc| pc.front);
    let mut best: Option<(i64, usize, BTreeMap<Id, u16>)> = None;
    for nodes in SIZES.into_iter().filter(|&nodes| nodes <= pcs.len()) {
        let cost: Vec<Vec<i64>> = (0..nodes)
            .map(|place| {
                pcs.iter()
                    .map(|pc| {
                        let lacks = needs(place, nodes) & !pc.held;
                        let elsewhere = if fronted && place == 0 && !pc.front {
                            ELSEWHERE
                        } else {
                            0
                        };
                        let copies = if lacks == 0 {
                            0
                        } else {
                            i64::from(lacks.count_ones()) * FILE
                                - i64::from((lacks & pc.wanted).count_ones())
                                + if slow(pc.id) { SLOW } else { 0 }
                        };
                        elsewhere + copies
                    })
                    .collect()
            })
            .collect();
        let taken = cheapest(&cost);
        let total: i64 = taken
            .iter()
            .enumerate()
            .map(|(place, &pc)| cost[place][pc])
            .sum();
        if best.as_ref().is_none_or(|(least, ..)| total < *least) {
            let given = taken
                .iter()
                .enumerate()
                .filter(|&(place, &pc)| needs(place, nodes) & !pcs[pc].held != 0)
                .map(|(place, &pc)| (pcs[pc].id, needs(place, nodes)))
                .collect();
            best = Some((total, nodes, given));
        }
    }
    best.map(|(_, nodes, given)| (nodes, given))
}

/// How many sets of files the PCs are divided among: a PC holds the files of its place in the next ring smaller than the largest they can form (R5), so that one PC lost leaves that ring ready.
pub fn sets(pcs: usize) -> usize {
    (largest(pcs) / 2).max(2)
}

/// The files each PC should hold, for the PCs known (`pcs`; fewer than two: nothing). The PCs are divided evenly among the sets, each in the set it was asked to hold before, or else where it already holds the
/// most, and a PC people ask from holds the files of place 0.
pub fn holdings(pcs: &[Pc]) -> BTreeMap<Id, u16> {
    let mut out = BTreeMap::new();
    if pcs.len() < 2 {
        return out;
    }
    let sets = sets(pcs.len());
    let (least, more) = (pcs.len() / sets, pcs.len() % sets);
    let mut count = vec![0_usize; sets];
    let mut set_of: BTreeMap<Id, usize> = BTreeMap::new();
    if let Some(front) = pcs
        .iter()
        .filter(|pc| pc.front)
        .min_by_key(|pc| ((pc.held & needs(0, sets)).count_zeros(), pc.id))
    {
        set_of.insert(front.id, 0);
        count[0] += 1;
    }
    // the stronger a PC's tie to a set the earlier it is placed: asked of it before (a copy under way is not thrown away), then the files of the set it holds, then those of the set it was asked for
    let tie = |pc: &Pc, set: usize| {
        (
            pc.wanted == needs(set, sets),
            (pc.held & needs(set, sets)).count_ones(),
            (pc.wanted & needs(set, sets)).count_ones(),
        )
    };
    let mut wishes: Vec<((bool, u32, u32), Id, usize)> = pcs
        .iter()
        .flat_map(|pc| (0..sets).map(move |set| (tie(pc, set), pc.id, set)))
        .collect();
    wishes.sort_by_key(|&(tie, id, set)| (std::cmp::Reverse(tie), id, set));
    // every set its least first, then the PCs left over, one more to as many sets as the division leaves over
    for most in [least, least + 1] {
        for &(_, id, set) in &wishes {
            let over = count.iter().filter(|&&n| n > least).count();
            if !set_of.contains_key(&id) && count[set] < most && (count[set] < least || over < more)
            {
                set_of.insert(id, set);
                count[set] += 1;
            }
        }
    }
    for (id, set) in set_of {
        out.insert(id, needs(set, sets));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pcs(held: &[u16]) -> Vec<Pc> {
        held.iter()
            .enumerate()
            .map(|(i, &held)| Pc {
                id: 100 + i as Id,
                held,
                front: false,
                place: None,
                wanted: 0,
            })
            .collect()
    }

    /// `count` PCs that hold what `holdings` gives them from nothing, the first one a PC people ask from.
    fn dealt(count: usize) -> Vec<Pc> {
        let mut all = pcs(&vec![0; count]);
        all[0].front = true;
        let wanted = holdings(&all);
        for pc in &mut all {
            (pc.held, pc.wanted) = (wanted[&pc.id], wanted[&pc.id]);
        }
        all
    }

    #[test]
    fn a_place_needs_its_files_of_sixteen() {
        assert_eq!(needs(0, 16), 0x0001);
        assert_eq!(needs(15, 16), 0x8000);
        assert_eq!(needs(1, 8), 0x000c);
        assert_eq!(needs(3, 4), 0xf000);
        assert_eq!(needs(1, 2), 0xff00);
        for nodes in SIZES {
            assert_eq!(
                (0..nodes).fold(0_u16, |all, p| all | needs(p, nodes)),
                u16::MAX
            );
        }
    }

    #[test]
    fn the_largest_ring_the_files_allow_is_taken() {
        // sixteen PCs holding everything: sixteen; fifteen: eight; one: none
        assert_eq!(ring(&pcs(&[u16::MAX; 16])).unwrap().len(), 16);
        assert_eq!(ring(&pcs(&[u16::MAX; 15])).unwrap().len(), 8);
        assert_eq!(ring(&pcs(&[u16::MAX; 3])).unwrap().len(), 2);
        assert_eq!(ring(&pcs(&[u16::MAX; 1])), None);
        // two PCs with the same half: no ring; with the two halves: a ring of two, each in the place its half is of
        assert_eq!(ring(&pcs(&[0x00ff, 0x00ff])), None);
        assert_eq!(ring(&pcs(&[0xff00, 0x00ff])).unwrap(), vec![101, 100]);
        // a place can be filled only after another PC gives up the one it took first
        assert_eq!(ring(&pcs(&[u16::MAX, 0x00ff])).unwrap(), vec![101, 100]);
    }

    #[test]
    fn a_place_changes_hands_only_when_it_must() {
        let mut all = pcs(&[u16::MAX; 4]);
        for (pc, place) in all.iter_mut().zip([2, 0, 3, 1]) {
            pc.place = Some(place);
        }
        assert_eq!(ring(&all).unwrap(), vec![101, 103, 100, 102]);
        // one lost: a ring of two, the PCs that had places 0 and 1 first
        let ring = ring(&all[1..]).unwrap();
        assert_eq!(ring, vec![101, 103]);
    }

    #[test]
    fn node_zero_is_where_people_ask() {
        let mut all = pcs(&[u16::MAX; 4]);
        all[3].front = true;
        assert_eq!(ring(&all).unwrap()[0], 103);
        // the PC people ask from holds only the last files: it cannot be node 0, and node 0 is elsewhere (asked through its PC's supervisor)
        all[3].held = 0xf000;
        let elsewhere = ring(&all).unwrap();
        assert!(
            elsewhere.len() == 4 && elsewhere[0] != 103 && elsewhere[3] == 103,
            "{elsewhere:?}"
        );
        // where it could be node 0 of a smaller ring only, the larger ring is taken all the same, its node 0 elsewhere
        let mut four = pcs(&[0x000f, u16::MAX, u16::MAX]);
        four.push(Pc {
            id: 7,
            held: u16::MAX,
            front: true,
            place: None,
            wanted: 0,
        });
        let larger = ring(&four).unwrap();
        assert_eq!((larger.len(), larger[0]), (4, 100));
    }

    #[test]
    fn every_pc_holds_the_files_of_its_place_in_the_next_smaller_ring() {
        for (count, files) in [
            (2, 8),
            (3, 8),
            (4, 8),
            (7, 8),
            (8, 4),
            (15, 4),
            (16, 2),
            (24, 2),
        ] {
            let all = dealt(count);
            assert!(
                all.iter().all(|pc| pc.held.count_ones() == files),
                "{count}"
            );
            assert_eq!(
                all[0].held & 1,
                1,
                "{count}: the PC people ask from holds file 0"
            );
        }
    }

    #[test]
    fn what_is_dealt_forms_the_largest_ring_and_survives_any_one_loss() {
        for count in 2..=24 {
            let all = dealt(count);
            let full = largest(count);
            assert_eq!(ring(&all).map(|r| r.len()), Some(full), "{count}");
            if count < 4 {
                continue;
            }
            for lost in 1..count {
                let rest: Vec<Pc> = all
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != lost)
                    .map(|(_, pc)| *pc)
                    .collect();
                let formed = ring(&rest).map(|r| r.len()).unwrap_or(0);
                assert!(
                    formed >= full / 2,
                    "{count} PCs, PC {lost} lost: a ring of {formed}"
                );
            }
        }
    }

    #[test]
    fn of_sixteen_a_ring_of_eight_stands_while_one_pc_of_each_pair_is_left() {
        let all = dealt(16);
        let mut pairs: BTreeMap<u16, Vec<Pc>> = BTreeMap::new();
        for pc in &all {
            pairs.entry(pc.held).or_default().push(*pc);
        }
        assert_eq!(pairs.len(), 8);
        // one PC of every pair left (the one people ask from kept)
        let left: Vec<Pc> = pairs
            .values()
            .map(|two| *two.iter().max_by_key(|pc| pc.front).unwrap())
            .collect();
        assert_eq!(ring(&left).unwrap().len(), 8);
        // both PCs of one pair lost: no ring of eight, and with place 0 gone no ring that holds it
        let without: Vec<Pc> = all
            .iter()
            .filter(|pc| pc.held != needs(5, 8))
            .copied()
            .collect();
        assert_eq!(ring(&without).map(|r| r.len()), None);
    }

    #[test]
    fn the_fewest_copies_that_make_a_ring_are_found() {
        // sixteen dealt, the first PC holding everything besides; both PCs of a pair gone: a ring of eight at once, node 0 on the other PC of place 0 and the first PC in the pair's place
        let mut all = dealt(16);
        all[0].held = u16::MAX;
        let pair = needs(5, 8);
        let at_once = ring(
            &all.iter()
                .filter(|pc| pc.front || pc.held != pair)
                .copied()
                .collect::<Vec<_>>(),
        )
        .expect("a ring");
        assert!(
            at_once.len() == 8 && at_once[0] != all[0].id && at_once[5] == all[0].id,
            "{at_once:?}"
        );
        // that other PC gone too: a ring of eight is two files for one PC
        let mut left: Vec<Pc> = all
            .iter()
            .filter(|pc| pc.front || (pc.held != pair && pc.held != needs(0, 8)))
            .copied()
            .collect();
        assert_eq!((left.len(), ring(&left)), (13, None));
        let (nodes, given) = nearest(&left, u16::MAX, &|_| false).expect("a way");
        assert_eq!((nodes, given.len()), (8, 1));
        let (&chosen, &files) = given.iter().next().unwrap();
        assert_eq!(files, pair);
        // that one is slow: another is taken
        let (_, other) = nearest(&left, u16::MAX, &|id| id == chosen).expect("another way");
        assert!(
            other.len() == 1 && !other.contains_key(&chosen),
            "{other:?}"
        );
        // one that was asked for those files before is taken
        let asked = left.iter().rev().find(|pc| !pc.front).unwrap().id;
        left.iter_mut().find(|pc| pc.id == asked).unwrap().wanted = pair;
        assert!(
            nearest(&left, u16::MAX, &|_| false)
                .unwrap()
                .1
                .contains_key(&asked)
        );
        // once it has them the ring can be formed
        left.iter_mut().find(|pc| pc.id == asked).unwrap().held |= pair;
        assert_eq!(ring(&left).unwrap().len(), 8);
        // files nobody has: no way
        assert_eq!(nearest(&left, !pair, &|_| false), None);
        // two PCs, one with everything and one with nothing: half the files
        let two = [
            Pc {
                front: true,
                ..pcs(&[u16::MAX])[0]
            },
            Pc {
                id: 7,
                held: 0,
                front: false,
                place: None,
                wanted: 0,
            },
        ];
        assert_eq!(
            nearest(&two, u16::MAX, &|_| false),
            Some((2, [(7, 0xff00)].into_iter().collect()))
        );
        // a PC people ask from that holds nothing is node 0 all the same, and is given its files
        let mut asking = pcs(&[u16::MAX, 0]);
        asking[1].front = true;
        assert_eq!(
            nearest(&asking, u16::MAX, &|_| false),
            Some((2, [(101, 0x00ff)].into_iter().collect()))
        );
        // but not where that takes more copies: node 0 stays where its files are, and is asked through that PC
        let mut three = pcs(&[0x00ff, 0, 0]);
        three[1].front = true;
        let (nodes, given) = nearest(&three, u16::MAX, &|_| false).expect("a way");
        assert!(
            nodes == 2
                && given.len() == 1
                && !given.contains_key(&100)
                && given.values().all(|&f| f == 0xff00),
            "{given:?}"
        );
    }

    #[test]
    fn the_cheapest_choice_of_a_column_for_each_row() {
        assert_eq!(
            cheapest(&[vec![4, 1, 3], vec![2, 0, 5], vec![3, 2, 2]]),
            vec![1, 0, 2]
        );
        assert_eq!(cheapest(&[vec![7, 3, 9, 1], vec![1, 8, 8, 2]]), vec![3, 0]);
    }

    #[test]
    fn a_copy_under_way_is_not_thrown_away_for_a_pc_that_holds_everything() {
        // four PCs: one people ask from, one that holds all sixteen files (a high id), two that hold nothing
        let mut all = pcs(&[0, 0, 0, u16::MAX]);
        all[0].front = true;
        let first = holdings(&all);
        // each begins to copy; asked again, nobody is moved
        for pc in &mut all[..3] {
            pc.wanted = first[&pc.id];
            let one = first[&pc.id] & first[&pc.id].wrapping_neg();
            pc.held = one;
        }
        all[3].wanted = first[&all[3].id];
        assert_eq!(holdings(&all), first);
    }

    #[test]
    fn what_a_pc_holds_already_decides_its_set() {
        // the sixteen are dealt; one leaves the list: the fifteen need four files each, and each keeps the two it has
        let all = dealt(16);
        let wanted = holdings(&all[..15]);
        for pc in &all[..15] {
            assert_eq!(
                wanted[&pc.id] & pc.held,
                pc.held,
                "PC {} would drop files it holds",
                pc.id
            );
        }
        // and back to sixteen from four files each: every PC's two are among its four, nothing to copy
        let mut four = all.clone();
        for pc in &mut four[..15] {
            (pc.held, pc.wanted) = (wanted[&pc.id], wanted[&pc.id]);
        }
        let again = holdings(&four);
        for pc in &four {
            assert_eq!(again[&pc.id] & !pc.held, 0, "PC {} would copy", pc.id);
        }
    }
}
