//! Laboratory dispatcher: four lanes and at most three joined helper threads (`execute`), or any ring of up to 16 owners (`execute_assigned_n`, ADR 0083).
//! A lane receives all of a layer's experts it owns in one call, so a remote lane can keep the
//! requests pipelined on its connection.
use mesh_model::{Result, TokenGroup};
use serde_json::{Value, json};
use std::{sync::Arc, time::Instant};
type Rows = Vec<(usize, Vec<f32>)>;
/// Most owners a ring of the laboratory has.
pub const MAX_LANES: usize = 16;
#[derive(Default)]
pub struct Stats {
    pub groups: usize,
    pub parallel_groups: usize,
    /// Layers in which every lane was asked for something.
    pub four_lane_groups: usize,
    pub lane_calls: [usize; MAX_LANES],
    pub lane_ms: [f64; MAX_LANES],
    /// The owners of the ring the calls went to (0 until a call is made, reported as 4).
    pub owners: usize,
    pub wall_ms: f64,
    /// Lane calls by the number of experts they carried (index 0 is unused), and the milliseconds those calls took as the caller saw
    /// them: how long a call lasts as a function of its size says what a call costs besides its experts.
    pub size_calls: [usize; 9],
    pub size_ms: [f64; 9],
    /// Layers by the most experts any one lane was asked for in that layer: how unevenly the choice of a layer falls on the owners.
    pub busiest_layers: [usize; 9],
    /// The milliseconds of the slowest lane of each layer, summed over the layers: the layer cannot end before it does.
    pub slowest_lane_ms: f64,
    /// Experts that were asked of an owner other than the one `id % 4` names (ADR 0078).
    pub non_primary_experts: usize,
}
impl Stats {
    /// Records what one layer's lanes were asked for and how long each took.
    fn note_layer(&mut self, counts: &[usize], times: &[f64]) {
        let (mut slowest, mut busiest) = (0_f64, 0);
        for (count, time) in counts.iter().zip(times) {
            if *count > 0 {
                let size = (*count).min(8);
                self.size_calls[size] += 1;
                self.size_ms[size] += time;
                slowest = slowest.max(*time);
                busiest = busiest.max(size);
            }
        }
        self.busiest_layers[busiest] += 1;
        self.slowest_lane_ms += slowest;
    }
    pub fn report(&self) -> Value {
        let owners = self.owners.max(4);
        json!({"groups":self.groups,"parallel_groups":self.parallel_groups,
            "four_lane_groups":self.four_lane_groups,"lane_calls":&self.lane_calls[..owners],
            "lane_ms":&self.lane_ms[..owners],"dispatch_wall_ms":self.wall_ms,"max_lanes":owners,"max_helper_threads":owners-1,"owners":owners,
            "size_calls":self.size_calls,"size_ms":self.size_ms,"busiest_layers":self.busiest_layers,
            "slowest_lane_ms":self.slowest_lane_ms,"non_primary_experts":self.non_primary_experts})
    }
}
pub fn lane(id: usize) -> usize {
    id % 4
}
/// The primary owner of expert `id` in a ring of `owners`.
#[allow(dead_code)]
pub fn lane_n(id: usize, owners: usize) -> usize {
    id % owners
}
/// Most experts a layer can have. It was 64 (OLMoE); Qwen3-30B-A3B has 128 a layer, and its user stopped with "invalid bounded four-lane group" at the first token (ADR 0098).
const MAX_LAYER_EXPERTS: usize = 256;
/// The experts of one layer must be a sorted, bounded set of distinct in-layer identifiers.
fn check(ids: &[usize], width: usize) -> Result<()> {
    if ids.is_empty()
        || ids.len() > 8
        || width == 0
        || width > 65536
        || ids.iter().any(|i| *i >= MAX_LAYER_EXPERTS)
        || ids.windows(2).any(|w| w[0] >= w[1])
    {
        return Err("invalid bounded four-lane group".into());
    }
    Ok(())
}
/// What one lane is asked for a layer: the experts of `group` (the ones of the layer's selection that it owns) over the layer's input.
#[allow(dead_code)]
pub struct LaneJob {
    pub layer: usize,
    pub group: Vec<usize>,
    pub input: Arc<Vec<f32>>,
}
/// What a lane answers: one output per expert of its group, or why not, and the milliseconds it took.
#[allow(dead_code)]
pub type LaneAnswer = (Result<Vec<Vec<f32>>>, f64);
/// The experts of `ids` owned by lane `target` go to `f` together; it returns one output per id, in
/// order. A lane with no expert is not called and takes no time.
fn run_lane(
    ids: &[usize],
    target: usize,
    f: &mut impl FnMut(&[usize]) -> Result<Vec<Vec<f32>>>,
) -> Result<(Rows, f64)> {
    let group: Vec<usize> = ids
        .iter()
        .copied()
        .filter(|id| lane(*id) == target)
        .collect();
    if group.is_empty() {
        return Ok((Vec::new(), 0.));
    }
    let start = Instant::now();
    let values = f(&group)?;
    let elapsed = start.elapsed().as_secs_f64() * 1000.;
    if values.len() != group.len() {
        return Err("lane result count mismatch".into());
    }
    Ok((group.into_iter().zip(values).collect(), elapsed))
}
// Four independently borrowed closures keep local and remote state disjoint.
#[allow(clippy::too_many_arguments)]
pub fn execute(
    ids: &[usize],
    width: usize,
    parallel: bool,
    mut local: impl FnMut(&[usize]) -> Result<Vec<Vec<f32>>>,
    mut first: impl FnMut(&[usize]) -> Result<Vec<Vec<f32>>> + Send,
    mut second: impl FnMut(&[usize]) -> Result<Vec<Vec<f32>>> + Send,
    mut third: impl FnMut(&[usize]) -> Result<Vec<Vec<f32>>> + Send,
    stats: &mut Stats,
) -> Result<Vec<Vec<f32>>> {
    check(ids, width)?;
    let start = Instant::now();
    let mut counts = [0; 4];
    for id in ids {
        counts[lane(*id)] += 1;
    }
    let active = counts.iter().filter(|n| **n > 0).count();
    let (mut rows, times) = if parallel && active > 1 {
        let (a, b, c, d) = std::thread::scope(|scope| -> Result<_> {
            let one = std::thread::Builder::new()
                .name("mesh-expert-shard-1".into())
                .spawn_scoped(scope, || run_lane(ids, 1, &mut first))?;
            let two = match std::thread::Builder::new()
                .name("mesh-expert-shard-2".into())
                .spawn_scoped(scope, || run_lane(ids, 2, &mut second))
            {
                Ok(job) => job,
                Err(error) => {
                    let _ = one.join();
                    return Err(error.into());
                }
            };
            let three = match std::thread::Builder::new()
                .name("mesh-expert-shard-3".into())
                .spawn_scoped(scope, || run_lane(ids, 3, &mut third))
            {
                Ok(job) => job,
                Err(e) => {
                    let _ = one.join();
                    let _ = two.join();
                    return Err(e.into());
                }
            };
            let local_result = run_lane(ids, 0, &mut local);
            // Join every helper before inspecting any returned error or panic.
            let first_result = one.join();
            let second_result = two.join();
            let third_result = three.join();
            Ok((
                local_result?,
                first_result.map_err(|_| "first remote lane panicked")??,
                second_result.map_err(|_| "second remote lane panicked")??,
                third_result.map_err(|_| "third remote lane panicked")??,
            ))
        })?;
        let mut rows = a.0;
        rows.extend(b.0);
        rows.extend(c.0);
        rows.extend(d.0);
        (rows, [a.1, b.1, c.1, d.1])
    } else {
        let mut rows = Vec::new();
        let mut times = [0.; 4];
        for (target, time) in times.iter_mut().enumerate() {
            let (part, elapsed) = match target {
                0 => run_lane(ids, 0, &mut local)?,
                1 => run_lane(ids, 1, &mut first)?,
                2 => run_lane(ids, 2, &mut second)?,
                _ => run_lane(ids, 3, &mut third)?,
            };
            rows.extend(part);
            *time = elapsed;
        }
        (rows, times)
    };
    rows.sort_unstable_by_key(|r| r.0);
    if rows.len() != ids.len()
        || rows.iter().zip(ids).any(|((id, x), expected)| {
            id != expected || x.len() != width || x.iter().any(|v| !v.is_finite())
        })
    {
        return Err("four-lane result contract violated".into());
    }
    stats.owners = 4;
    stats.groups += 1;
    stats.parallel_groups += usize::from(parallel && active > 1);
    stats.four_lane_groups += usize::from(parallel && active == 4);
    for i in 0..4 {
        stats.lane_calls[i] += counts[i];
        stats.lane_ms[i] += times[i];
    }
    stats.note_layer(&counts, &times);
    stats.wall_ms += start.elapsed().as_secs_f64() * 1000.;
    Ok(rows.into_iter().map(|(_, x)| x).collect())
}

/// `execute` without a thread started for the call: the lanes 1 to 3 that have experts are handed their jobs through `submit` (to
/// long-lived threads, which `collect` waits for) while this thread runs lane 0 itself through `here`; a layer whose experts all
/// belong to one lane is run on this thread. The outputs, their order, the checks and the statistics are those of `execute`.
/// Every job that went out is collected before any failure is returned, so that no answer is left for a later call.
// The lanes index several parallel arrays (groups, answers, times).
#[allow(dead_code, clippy::too_many_arguments)]
pub fn execute_assigned<J>(
    ids: &[usize],
    lanes: &[usize],
    width: usize,
    make_job: impl Fn(Vec<usize>) -> J,
    submit: impl FnMut(usize, J) -> Result<()>,
    collect: impl FnMut(usize) -> Result<LaneAnswer>,
    here: impl FnMut(usize, J) -> LaneAnswer,
    stats: &mut Stats,
) -> Result<Vec<Vec<f32>>> {
    execute_assigned_n(ids, lanes, 4, width, make_job, submit, collect, here, stats)
}

/// `execute_assigned` over a ring of `owners` lanes (ADR 0083): lane 0 is this thread, lanes 1 to `owners - 1` are handed their jobs.
// The lanes index several parallel arrays (groups, answers, times).
#[allow(dead_code, clippy::needless_range_loop, clippy::too_many_arguments)]
pub fn execute_assigned_n<J>(
    ids: &[usize],
    lanes: &[usize],
    owners: usize,
    width: usize,
    make_job: impl Fn(Vec<usize>) -> J,
    mut submit: impl FnMut(usize, J) -> Result<()>,
    mut collect: impl FnMut(usize) -> Result<LaneAnswer>,
    mut here: impl FnMut(usize, J) -> LaneAnswer,
    stats: &mut Stats,
) -> Result<Vec<Vec<f32>>> {
    check(ids, width)?;
    if owners == 0
        || owners > MAX_LANES
        || lanes.len() != ids.len()
        || lanes.iter().any(|l| *l >= owners)
    {
        return Err("invalid lane assignment".into());
    }
    let start = Instant::now();
    let groups: Vec<Vec<usize>> = (0..owners)
        .map(|target| {
            ids.iter()
                .zip(lanes)
                .filter(|(_, l)| **l == target)
                .map(|(id, _)| *id)
                .collect()
        })
        .collect();
    let counts: Vec<usize> = groups.iter().map(Vec::len).collect();
    let active = counts.iter().filter(|n| **n > 0).count();
    let mut answers: Vec<Option<LaneAnswer>> = (0..owners).map(|_| None).collect();
    if active > 1 {
        let mut submitted = Vec::new();
        let mut failure = None;
        for target in 1..owners {
            if groups[target].is_empty() {
                continue;
            }
            match submit(target, make_job(groups[target].clone())) {
                Ok(()) => submitted.push(target),
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            }
        }
        if failure.is_none() && !groups[0].is_empty() {
            answers[0] = Some(here(0, make_job(groups[0].clone())));
        }
        let collected: Vec<_> = submitted
            .iter()
            .map(|target| (*target, collect(*target)))
            .collect();
        if let Some(error) = failure {
            return Err(error);
        }
        for (target, answer) in collected {
            answers[target] = Some(answer?);
        }
    } else {
        let target = counts.iter().position(|n| *n > 0).ok_or("no expert")?;
        answers[target] = Some(here(target, make_job(groups[target].clone())));
    }
    let mut rows = Vec::new();
    let mut times = [0.; MAX_LANES];
    for target in 0..owners {
        if let Some((values, elapsed)) = answers[target].take() {
            let values = values?;
            if values.len() != groups[target].len() {
                return Err("lane result count mismatch".into());
            }
            rows.extend(groups[target].iter().copied().zip(values));
            times[target] = elapsed;
        }
    }
    rows.sort_unstable_by_key(|r| r.0);
    if rows.len() != ids.len()
        || rows.iter().zip(ids).any(|((id, x), expected)| {
            id != expected || x.len() != width || x.iter().any(|v| !v.is_finite())
        })
    {
        return Err("lane result contract violated".into());
    }
    stats.owners = owners;
    stats.groups += 1;
    stats.parallel_groups += usize::from(active > 1);
    stats.four_lane_groups += usize::from(active == owners);
    for i in 0..owners {
        stats.lane_calls[i] += counts[i];
        stats.lane_ms[i] += times[i];
    }
    stats.non_primary_experts += ids
        .iter()
        .zip(lanes)
        .filter(|(id, l)| lane_n(**id, owners) != **l)
        .count();
    stats.note_layer(&counts, &times[..owners]);
    stats.wall_ms += start.elapsed().as_secs_f64() * 1000.;
    Ok(rows.into_iter().map(|(_, x)| x).collect())
}

/// `execute_assigned` with every expert asked of the owner `id % 4` names, as before replicas existed.
#[allow(dead_code)]
pub fn execute_fanned<J>(
    ids: &[usize],
    width: usize,
    make_job: impl Fn(Vec<usize>) -> J,
    submit: impl FnMut(usize, J) -> Result<()>,
    collect: impl FnMut(usize) -> Result<LaneAnswer>,
    here: impl FnMut(usize, J) -> LaneAnswer,
    stats: &mut Stats,
) -> Result<Vec<Vec<f32>>> {
    let lanes: Vec<usize> = ids.iter().map(|id| lane(*id)).collect();
    execute_assigned(ids, &lanes, width, make_job, submit, collect, here, stats)
}

/// Where each expert of a layer is asked when some experts are held by two owners (ADR 0078): expert `id` is held by lane `id % 4`
/// and by the next one, `usable(lane, id)` says which of the two may be asked. Among the assignments the one with the fewest experts
/// on the busiest lane is chosen (the layer cannot end before it does), then the one with the fewest experts away from their
/// primary lane, then the first in the order primary-before-next, so the choice is deterministic. At most eight experts with two
/// options each: every assignment is tried. An expert that no lane may serve is an error.
#[allow(dead_code)]
pub fn assign(ids: &[usize], usable: impl Fn(usize, usize) -> bool) -> Result<Vec<usize>> {
    assign_n(ids, 4, usable)
}

/// `assign` for a ring of `owners` (ADR 0083): expert `id` is held by lane `id % owners` and by the next one.
#[allow(dead_code)]
pub fn assign_n(
    ids: &[usize],
    owners: usize,
    usable: impl Fn(usize, usize) -> bool,
) -> Result<Vec<usize>> {
    check(ids, 1)?;
    if owners == 0 || owners > MAX_LANES {
        return Err("invalid ring of owners".into());
    }
    let options: Vec<Vec<usize>> = ids
        .iter()
        .map(|id| {
            let primary = lane_n(*id, owners);
            [primary, (primary + 1) % owners]
                .into_iter()
                .filter(|l| usable(*l, *id))
                .collect::<Vec<_>>()
        })
        .map(|mut options| {
            // With one owner the two are the same lane.
            options.dedup();
            options
        })
        .collect();
    if options.iter().any(Vec::is_empty) {
        return Err("an expert has no owner that may serve it".into());
    }
    let mut best: Option<((usize, usize), Vec<usize>)> = None;
    let mut choice = vec![0_usize; ids.len()];
    loop {
        let lanes: Vec<usize> = options.iter().zip(&choice).map(|(o, c)| o[*c]).collect();
        let mut load = [0_usize; MAX_LANES];
        for l in &lanes {
            load[*l] += 1;
        }
        let away = lanes
            .iter()
            .zip(ids)
            .filter(|(l, id)| **l != lane_n(**id, owners))
            .count();
        let key = (load.iter().copied().max().unwrap_or(0), away);
        if best.as_ref().is_none_or(|(k, _)| key < *k) {
            best = Some((key, lanes));
        }
        let mut i = 0;
        loop {
            if i == choice.len() {
                return best
                    .map(|(_, lanes)| lanes)
                    .ok_or_else(|| "no assignment".into());
            }
            choice[i] += 1;
            if choice[i] < options[i].len() {
                break;
            }
            choice[i] = 0;
            i += 1;
        }
    }
}

/// Whether the second owner of the expert with global identifier `global` may be used when `percent` of the experts may have it:
/// a fixed pseudo-random share of the experts, the same on every peer.
#[allow(dead_code)]
pub fn replica_used(global: usize, percent: usize) -> bool {
    (((global as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 33) % 100) < percent as u64
}

/// Where each group of a pass is asked when some experts are held by two owners (ADR 0078, ADR 0100): the group of expert `id` goes to `id % owners` or, when `usable` allows it, to the
/// next owner, whichever has the fewer rows to compute so far (a group counts its tokens, and one more for the expert's weights). The groups are placed from the one with the most
/// tokens down, so the choice is deterministic; an expert no owner may serve is an error. The several rows of a verification choose up to 8 experts each, too many for the
/// exhaustive search `assign_n` does for one row.
#[allow(dead_code)]
pub fn assign_groups_n(
    groups: &[TokenGroup],
    owners: usize,
    usable: impl Fn(usize, usize) -> bool,
) -> Result<Vec<usize>> {
    if owners == 0 || owners > MAX_LANES {
        return Err("invalid ring of owners".into());
    }
    let mut order: Vec<usize> = (0..groups.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(groups[i].tokens.len()), groups[i].expert));
    let mut load = [0_usize; MAX_LANES];
    let mut lanes = vec![0_usize; groups.len()];
    for i in order {
        let primary = lane_n(groups[i].expert, owners);
        let options: Vec<usize> = [primary, (primary + 1) % owners]
            .into_iter()
            .filter(|l| usable(*l, groups[i].expert))
            .collect();
        let chosen = options
            .iter()
            .copied()
            .min_by_key(|l| (load[*l], usize::from(*l != primary)))
            .ok_or("an expert has no owner that may serve it")?;
        load[chosen] += groups[i].tokens.len() + 1;
        lanes[i] = chosen;
    }
    improve_assignment(groups, owners, &usable, &mut load, &mut lanes);
    Ok(lanes)
}

/// The greedy placement of `assign_groups_n` can leave the busiest owner with more than it needs (it places a group before it knows the later ones): while some group of the most loaded owner may go
/// to its other owner and that lowers the largest of the two loads, it goes (the first such group in index order, so the result is deterministic). Each move strictly lowers the sum of the squares of
/// the loads, so it ends; the largest load never rises. The cost of a group is what the greedy counts: its tokens and one more for the expert's weights.
#[allow(dead_code)]
fn improve_assignment(
    groups: &[TokenGroup],
    owners: usize,
    usable: &impl Fn(usize, usize) -> bool,
    load: &mut [usize; MAX_LANES],
    lanes: &mut [usize],
) {
    loop {
        let heaviest = (0..owners)
            .max_by_key(|&l| (load[l], std::cmp::Reverse(l)))
            .unwrap_or(0);
        let mut moved = false;
        for i in 0..groups.len() {
            if lanes[i] != heaviest {
                continue;
            }
            let cost = groups[i].tokens.len() + 1;
            let primary = lane_n(groups[i].expert, owners);
            let other = if heaviest == primary {
                (primary + 1) % owners
            } else {
                primary
            };
            if other == heaviest || !usable(other, groups[i].expert) {
                continue;
            }
            // Moving helps when the other owner stays below the heaviest one's present load.
            if load[other] + cost < load[heaviest] {
                load[heaviest] -= cost;
                load[other] += cost;
                lanes[i] = other;
                moved = true;
                break;
            }
        }
        if !moved {
            return;
        }
    }
}

/// The experts of one layer for several rows, each with the rows that chose it, asked of a ring of `owners` lanes (ADR 0100): lane 0 is this thread, lanes 1 to `owners - 1` are handed
/// their jobs. `lanes[i]` is the owner of `groups[i]`; `make_job` builds a lane's job from the indices of its groups, and a lane answers one output of `tokens * width` values per group, in
/// order. A lane with no group is not asked. A lane that fails or answers another shape fails the step.
// The lanes index several parallel arrays (groups, answers, times).
#[allow(dead_code, clippy::needless_range_loop, clippy::too_many_arguments)]
pub fn execute_groups_n<J>(
    groups: &[TokenGroup],
    lanes: &[usize],
    owners: usize,
    width: usize,
    make_job: impl Fn(&[usize]) -> J,
    mut submit: impl FnMut(usize, J) -> Result<()>,
    mut collect: impl FnMut(usize) -> Result<LaneAnswer>,
    mut here: impl FnMut(usize, J) -> LaneAnswer,
    stats: &mut Stats,
) -> Result<Vec<Vec<f32>>> {
    if groups.is_empty()
        || groups.len() > MAX_LAYER_EXPERTS
        || width == 0
        || width > 65536
        || groups
            .iter()
            .any(|g| g.expert >= MAX_LAYER_EXPERTS || g.tokens.is_empty())
        || groups.windows(2).any(|w| w[0].expert >= w[1].expert)
        || owners == 0
        || owners > MAX_LANES
        || lanes.len() != groups.len()
        || lanes.iter().any(|l| *l >= owners)
    {
        return Err("invalid token groups or lane assignment".into());
    }
    let start = Instant::now();
    let members: Vec<Vec<usize>> = (0..owners)
        .map(|target| (0..groups.len()).filter(|&i| lanes[i] == target).collect())
        .collect();
    let counts: Vec<usize> = members.iter().map(Vec::len).collect();
    let active = counts.iter().filter(|n| **n > 0).count();
    let mut answers: Vec<Option<LaneAnswer>> = (0..owners).map(|_| None).collect();
    if active > 1 {
        let mut submitted = Vec::new();
        let mut failure = None;
        for target in 1..owners {
            if members[target].is_empty() {
                continue;
            }
            match submit(target, make_job(&members[target])) {
                Ok(()) => submitted.push(target),
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            }
        }
        if failure.is_none() && !members[0].is_empty() {
            answers[0] = Some(here(0, make_job(&members[0])));
        }
        // Every answer asked for is taken before any error is looked at, so that the next layer never reads a stale one.
        let collected: Vec<_> = submitted
            .iter()
            .map(|target| (*target, collect(*target)))
            .collect();
        if let Some(error) = failure {
            return Err(error);
        }
        for (target, answer) in collected {
            answers[target] = Some(answer?);
        }
    } else {
        let target = counts.iter().position(|n| *n > 0).ok_or("no expert")?;
        answers[target] = Some(here(target, make_job(&members[target])));
    }
    let mut results: Vec<Option<Vec<f32>>> = vec![None; groups.len()];
    let mut times = [0.; MAX_LANES];
    for target in 0..owners {
        if let Some((values, elapsed)) = answers[target].take() {
            let values = values?;
            if values.len() != members[target].len() {
                return Err("lane result count mismatch".into());
            }
            for (&i, value) in members[target].iter().zip(values) {
                if value.len() != groups[i].tokens.len() * width
                    || value.iter().any(|v| !v.is_finite())
                {
                    return Err("token group result contract violated".into());
                }
                results[i] = Some(value);
            }
            times[target] = elapsed;
        }
    }
    stats.owners = owners;
    stats.groups += 1;
    stats.parallel_groups += usize::from(active > 1);
    stats.four_lane_groups += usize::from(active == owners);
    for i in 0..owners {
        stats.lane_calls[i] += counts[i];
        stats.lane_ms[i] += times[i];
    }
    stats.non_primary_experts += groups
        .iter()
        .zip(lanes)
        .filter(|(g, l)| lane_n(g.expert, owners) != **l)
        .count();
    stats.note_layer(&counts, &times[..owners]);
    stats.wall_ms += start.elapsed().as_secs_f64() * 1000.;
    results
        .into_iter()
        .map(|r| r.ok_or_else(|| "token group lost".into()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    fn values(ids: &[usize]) -> Result<Vec<Vec<f32>>> {
        Ok(ids.iter().map(|id| vec![*id as f32]).collect())
    }
    #[test]
    fn ordering_and_all_four_lanes_run_concurrently() {
        let ids = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut serial = Stats::default();
        let mut parallel = Stats::default();
        assert_eq!(
            execute(&ids, 1, false, values, values, values, values, &mut serial).unwrap(),
            execute(&ids, 1, true, values, values, values, values, &mut parallel).unwrap()
        );
        assert_eq!(parallel.lane_calls[..4], [2; 4]);
        assert_eq!(parallel.four_lane_groups, 1);
        // A watchdog releases rendezvous even if a regression serializes dispatch.
        // Channels, rather than an unbounded Barrier wait, bound the test failure.
        let (tx, rx) = std::sync::mpsc::channel();
        let gates: Vec<_> = (0..4)
            .map(|_| std::sync::mpsc::sync_channel::<()>(1))
            .collect();
        let (senders, mut receivers): (Vec<_>, Vec<_>) = gates.into_iter().unzip();
        let done = std::thread::spawn(move || {
            for _ in 0..4 {
                rx.recv_timeout(std::time::Duration::from_secs(2))?;
            }
            for s in senders {
                s.send(()).unwrap();
            }
            Ok::<_, std::sync::mpsc::RecvTimeoutError>(())
        });
        let d = receivers.pop().unwrap();
        let c = receivers.pop().unwrap();
        let b = receivers.pop().unwrap();
        let a = receivers.pop().unwrap();
        let rendezvous =
            |ids: &[usize], gate: &std::sync::mpsc::Receiver<()>| -> Result<Vec<Vec<f32>>> {
                tx.send(())?;
                gate.recv_timeout(std::time::Duration::from_secs(3))?;
                values(ids)
            };
        execute(
            &[0, 1, 2, 3],
            1,
            true,
            |i| rendezvous(i, &a),
            move |i| rendezvous(i, &b),
            move |i| rendezvous(i, &c),
            move |i| rendezvous(i, &d),
            &mut Stats::default(),
        )
        .unwrap();
        done.join().unwrap().unwrap();
    }
    #[test]
    fn a_lane_receives_all_its_experts_of_the_layer_in_one_call_and_an_idle_lane_none() {
        let calls = std::sync::Mutex::new(Vec::new());
        let record = |lane: usize| {
            let calls = &calls;
            move |ids: &[usize]| {
                calls.lock().unwrap().push((lane, ids.to_vec()));
                values(ids)
            }
        };
        for parallel in [false, true] {
            calls.lock().unwrap().clear();
            let mut stats = Stats::default();
            let out = execute(
                &[1, 4, 5, 8, 9, 13],
                1,
                parallel,
                record(0),
                record(1),
                record(2),
                record(3),
                &mut stats,
            )
            .unwrap();
            assert_eq!(
                out,
                [1., 4., 5., 8., 9., 13.].map(|x| vec![x]).to_vec(),
                "outputs follow the order of the ids"
            );
            let mut seen = calls.lock().unwrap().clone();
            seen.sort();
            // Lane 0: 4 and 8; lane 1: 1, 5, 9 and 13; lanes 2 and 3 own nothing and are not called.
            assert_eq!(seen, [(0, vec![4, 8]), (1, vec![1, 5, 9, 13])]);
            assert_eq!(stats.lane_calls[..4], [2, 4, 0, 0]);
            assert_eq!(stats.lane_ms[2..4], [0., 0.]);
        }
    }
    #[test]
    fn the_fanned_dispatch_gives_what_the_threaded_one_gives_and_collects_every_job_before_failing()
    {
        use std::cell::RefCell;
        let sets: [&[usize]; 6] = [
            &[0, 1, 2, 3, 4, 5, 6, 7],
            &[1, 4, 5, 8, 9, 13],
            &[2],
            &[3, 7],
            &[0, 4, 8, 12],
            &[5, 6, 7, 9, 11],
        ];
        for ids in sets {
            let mut threaded = Stats::default();
            let mut fanned = Stats::default();
            let want =
                execute(ids, 1, true, values, values, values, values, &mut threaded).unwrap();
            let pending = RefCell::new(vec![None; 4]);
            let got = execute_fanned(
                ids,
                1,
                |group| group,
                |lane, job| {
                    assert!(lane >= 1 && pending.borrow()[lane].is_none());
                    pending.borrow_mut()[lane] = Some(job);
                    Ok(())
                },
                |lane| {
                    let job = pending.borrow_mut()[lane]
                        .take()
                        .expect("collected a job that was not submitted");
                    Ok((values(&job), 0.5))
                },
                |lane, job| {
                    assert!(
                        lane == 0 || pending.borrow()[lane].is_none(),
                        "a lane is run here only when it was not submitted"
                    );
                    (values(&job), 0.25)
                },
                &mut fanned,
            )
            .unwrap();
            assert_eq!(got, want, "{ids:?}");
            assert!(
                pending.borrow().iter().all(Option::is_none),
                "every submitted job was collected"
            );
            assert_eq!(
                (
                    threaded.groups,
                    threaded.parallel_groups,
                    threaded.four_lane_groups,
                    threaded.lane_calls
                ),
                (
                    fanned.groups,
                    fanned.parallel_groups,
                    fanned.four_lane_groups,
                    fanned.lane_calls
                )
            );
        }
        // A lane fails, or answers with the wrong number of outputs: the layer fails, and the other jobs were still collected.
        for broken in 0..4 {
            for short in [false, true] {
                let collected = RefCell::new(Vec::new());
                let result = execute_fanned(
                    &[0, 1, 2, 3, 4, 5],
                    1,
                    |group| group,
                    |_, _| Ok(()),
                    |lane| {
                        collected.borrow_mut().push(lane);
                        Ok(if lane == broken {
                            if short {
                                (Ok(vec![]), 0.)
                            } else {
                                (Err("lane failed".into()), 0.)
                            }
                        } else {
                            (
                                values(
                                    &[0, 1, 2, 3, 4, 5]
                                        .iter()
                                        .copied()
                                        .filter(|id| id % 4 == lane)
                                        .collect::<Vec<_>>(),
                                ),
                                0.,
                            )
                        })
                    },
                    |lane, job| {
                        if lane == broken {
                            if short {
                                (Ok(vec![]), 0.)
                            } else {
                                (Err("lane failed".into()), 0.)
                            }
                        } else {
                            (values(&job), 0.)
                        }
                    },
                    &mut Stats::default(),
                );
                assert!(result.is_err(), "lane {broken} short {short}");
                assert_eq!(
                    collected.borrow().len(),
                    3,
                    "the three other lanes were collected"
                );
            }
        }
        // A job that cannot be handed over fails the layer, after those that went out were collected.
        let collected = RefCell::new(Vec::new());
        let result = execute_fanned(
            &[0, 1, 2, 3],
            1,
            |group| group,
            |lane, _| {
                if lane == 2 {
                    Err("thread gone".into())
                } else {
                    Ok(())
                }
            },
            |lane| {
                collected.borrow_mut().push(lane);
                Ok((Ok(vec![vec![lane as f32]]), 0.))
            },
            |_, _| panic!("lane 0 does not run once a hand-over failed"),
            &mut Stats::default(),
        );
        assert!(result.is_err());
        assert_eq!(*collected.borrow(), [1]);
        // The same bad requests as `execute` are refused before any lane is asked.
        for ids in [
            vec![],
            vec![1, 1],
            vec![2, 1],
            vec![MAX_LAYER_EXPERTS],
            (0..9).collect(),
        ] {
            let never = |_: usize, _: Vec<usize>| -> Result<()> { panic!("asked") };
            assert!(
                execute_fanned(
                    &ids,
                    1,
                    |group| group,
                    never,
                    |_| panic!("collected"),
                    |_, _| panic!("run"),
                    &mut Stats::default()
                )
                .is_err()
            );
        }
        // A non-finite output breaks the contract.
        assert!(
            execute_fanned(
                &[0, 1],
                1,
                |group| group,
                |_, _| Ok(()),
                |_| Ok((Ok(vec![vec![f32::NAN]]), 0.)),
                |_, _| (Ok(vec![vec![0.]]), 0.),
                &mut Stats::default()
            )
            .is_err()
        );
    }

    #[test]
    fn each_layer_records_how_the_choice_fell_on_the_lanes_and_how_long_the_slowest_lane_took() {
        use std::cell::RefCell;
        // Lane 0 gets 4 and 8 (two experts), lane 1 gets 1, 5, 9 and 13 (four): the busiest lane of the layer carries four.
        let ids = [1, 4, 5, 8, 9, 13];
        let mut threaded = Stats::default();
        execute(&ids, 1, true, values, values, values, values, &mut threaded).unwrap();
        assert_eq!(threaded.size_calls, [0, 0, 1, 0, 1, 0, 0, 0, 0]);
        assert_eq!(threaded.busiest_layers, [0, 0, 0, 0, 1, 0, 0, 0, 0]);
        // Eight experts on four lanes, two each; the fan reports the times its lanes answer with.
        let pending = RefCell::new(vec![None; 4]);
        let mut fanned = Stats::default();
        for _ in 0..3 {
            execute_fanned(
                &[0, 1, 2, 3, 4, 5, 6, 7],
                1,
                |group| group,
                |lane, job| {
                    pending.borrow_mut()[lane] = Some(job);
                    Ok(())
                },
                |lane| {
                    let job = pending.borrow_mut()[lane].take().unwrap();
                    Ok((values(&job), 0.5))
                },
                |_, job| (values(&job), 0.25),
                &mut fanned,
            )
            .unwrap();
        }
        assert_eq!(fanned.size_calls, [0, 0, 12, 0, 0, 0, 0, 0, 0]);
        assert!((fanned.size_ms[2] - 3. * (0.25 + 3. * 0.5)).abs() < 1e-9);
        assert_eq!(fanned.busiest_layers, [0, 0, 3, 0, 0, 0, 0, 0, 0]);
        assert!((fanned.slowest_lane_ms - 3. * 0.5).abs() < 1e-9);
        let report = fanned.report();
        assert_eq!(report["busiest_layers"][2], 3);
        assert_eq!(report["size_calls"][2], 12);
    }

    /// The most experts on one lane over every way of giving each expert one of its two lanes (an independent check of `assign`).
    fn brute_force_busiest(ids: &[usize], usable: &dyn Fn(usize, usize) -> bool) -> usize {
        let options: Vec<Vec<usize>> = ids
            .iter()
            .map(|id| {
                [id % 4, (id % 4 + 1) % 4]
                    .into_iter()
                    .filter(|l| usable(*l, *id))
                    .collect()
            })
            .collect();
        let mut best = usize::MAX;
        for mask in 0..(1_u32 << ids.len()) {
            let mut load = [0; 4];
            let mut ok = true;
            for (i, o) in options.iter().enumerate() {
                let pick = (mask >> i) & 1;
                match o.get(pick as usize) {
                    Some(l) => load[*l] += 1,
                    None => ok = false,
                }
            }
            if ok {
                best = best.min(*load.iter().max().unwrap());
            }
        }
        best
    }

    #[test]
    fn the_assignment_balances_the_layer_and_is_deterministic_and_never_leaves_the_owners_that_hold_the_expert()
     {
        let mut seed = 12345_u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        for case in 0..400 {
            let mut ids: Vec<usize> = Vec::new();
            while ids.len() < 1 + case % 8 {
                let id = next() % 64;
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            ids.sort_unstable();
            // Some experts have no second owner.
            let second = |id: usize| next_bit(id, case);
            let usable = |l: usize, id: usize| l == id % 4 || (l == (id % 4 + 1) % 4 && second(id));
            let lanes = assign(&ids, usable).unwrap();
            assert_eq!(lanes, assign(&ids, usable).unwrap(), "deterministic");
            assert!(ids.iter().zip(&lanes).all(|(id, l)| usable(*l, *id)));
            let mut load = [0; 4];
            for l in &lanes {
                load[*l] += 1;
            }
            assert_eq!(
                *load.iter().max().unwrap(),
                brute_force_busiest(&ids, &usable),
                "{ids:?}"
            );
        }
        // Nothing replicated: every expert stays with its primary owner. All replicated: even layers are split evenly.
        let ids = [0, 1, 2, 3, 4, 5, 6, 7];
        assert_eq!(
            assign(&ids, |l, id| l == id % 4).unwrap(),
            [0, 1, 2, 3, 0, 1, 2, 3]
        );
        assert_eq!(
            assign(&[0, 1, 2, 3], |_, _| true).unwrap(),
            [0, 1, 2, 3],
            "ties stay with the primary owner"
        );
        // Four experts of lane 0 and four of lane 1: the busiest lane carries 3 at best (three lanes are in reach), not 4.
        let lopsided = [0, 1, 4, 5, 8, 9, 12, 13];
        let lanes = assign(&lopsided, |_, _| true).unwrap();
        let mut load = [0; 4];
        for l in &lanes {
            load[*l] += 1;
        }
        assert_eq!(*load.iter().max().unwrap(), 3);
        // An expert nobody may serve, and the checks of a layer.
        assert!(assign(&[0], |_, _| false).is_err());
        assert!(assign(&[], |_, _| true).is_err());
        assert!(assign(&[1, 1], |_, _| true).is_err());
    }
    /// A fixed pseudo-random half of the experts has a second owner in the test above.
    fn next_bit(id: usize, case: usize) -> bool {
        (id * 31 + case * 17) % 3 != 0
    }

    #[test]
    fn replicas_are_a_fixed_share_of_the_experts_and_the_assigned_dispatch_counts_the_experts_away_from_their_primary_owner()
     {
        assert!((0..1024).all(|g| !replica_used(g, 0)));
        assert!((0..1024).all(|g| replica_used(g, 100)));
        for percent in [25, 50, 75] {
            let used = (0..1024).filter(|g| replica_used(*g, percent)).count();
            assert!(
                used.abs_diff(1024 * percent / 100) < 60,
                "{percent}% gave {used}"
            );
            // A larger share contains the smaller one.
            assert!((0..1024).all(|g| !replica_used(g, percent) || replica_used(g, percent + 20)));
        }
        let ids = [0, 1, 4, 5, 8, 9];
        let lanes = [0, 2, 1, 1, 0, 2];
        let mut stats = Stats::default();
        let pending = std::cell::RefCell::new(vec![None; 4]);
        let out = execute_assigned(
            &ids,
            &lanes,
            1,
            |group| group,
            |lane, job| {
                pending.borrow_mut()[lane] = Some(job);
                Ok(())
            },
            |lane| {
                let job = pending.borrow_mut()[lane].take().unwrap();
                Ok((values(&job), 0.5))
            },
            |_, job| (values(&job), 0.25),
            &mut stats,
        )
        .unwrap();
        assert_eq!(
            out,
            ids.map(|id| vec![id as f32]).to_vec(),
            "outputs follow the order of the ids whichever lane ran them"
        );
        // Experts 1 (primary 1, asked of 2), 4 (primary 0, asked of 1) and 9 (primary 1, asked of 2) are away; 8 on lane 0 is home.
        assert_eq!(stats.non_primary_experts, 3);
        assert_eq!(stats.lane_calls[..4], [2, 2, 2, 0]);
        // A wrong number of lanes, or a lane out of range, is refused before anything is asked.
        for bad in [vec![0, 1], vec![0, 1, 2, 3, 4, 0]] {
            assert!(
                execute_assigned(
                    &ids,
                    &bad,
                    1,
                    |g| g,
                    |_, _| panic!("asked"),
                    |_| panic!("collected"),
                    |_, _| panic!("run"),
                    &mut Stats::default()
                )
                .is_err()
            );
        }
    }

    #[test]
    fn all_helpers_are_joined_on_error_or_panic() {
        for panic in [false, true] {
            let count = AtomicUsize::new(0);
            let result = execute(
                &[0, 1, 2, 3],
                1,
                true,
                |_| Err("injected local failure".into()),
                |_| {
                    if panic {
                        panic!("injected remote panic")
                    }
                    Err("remote failure".into())
                },
                |i| {
                    count.fetch_add(1, Ordering::SeqCst);
                    values(i)
                },
                |i| {
                    count.fetch_add(1, Ordering::SeqCst);
                    values(i)
                },
                &mut Stats::default(),
            );
            assert!(result.is_err());
            assert_eq!(count.load(Ordering::SeqCst), 2);
        }
    }
    #[test]
    fn the_experts_of_a_layer_of_128_are_accepted_and_assigned_over_a_ring_of_sixteen() {
        // Qwen3-30B-A3B: 128 experts a layer, 8 chosen a token (ADR 0098). The bound was 64 and refused the first token.
        let ids = [3, 40, 64, 77, 100, 101, 120, 127];
        assert!(check(&ids, 1).is_ok());
        assert!(check(&[MAX_LAYER_EXPERTS - 1], 1).is_ok());
        for owners in [4, 8, 16] {
            let lanes = assign_n(&ids, owners, |_, _| true).unwrap();
            assert_eq!(lanes.len(), ids.len());
            for (id, lane) in ids.iter().zip(&lanes) {
                // The primary owner, or the next one (the second copy).
                assert!([lane_n(*id, owners), (lane_n(*id, owners) + 1) % owners].contains(lane));
            }
        }
    }
    #[test]
    fn rejects_bad_input_before_execution_and_bad_output() {
        for ids in [
            vec![],
            vec![1, 1],
            vec![2, 1],
            vec![MAX_LAYER_EXPERTS],
            (0..9).collect(),
        ] {
            assert!(
                execute(
                    &ids,
                    1,
                    true,
                    |_| panic!("executed"),
                    values,
                    values,
                    values,
                    &mut Stats::default()
                )
                .is_err()
            );
        }
        assert!(
            execute(
                &[0, 1, 2, 3],
                1,
                true,
                values,
                values,
                values,
                |_| Ok(vec![vec![f32::NAN]]),
                &mut Stats::default()
            )
            .is_err()
        );
        // Wrong number of outputs for the lane's group.
        assert!(
            execute(
                &[0],
                1,
                true,
                |_| Ok(vec![]),
                values,
                values,
                values,
                &mut Stats::default()
            )
            .is_err()
        );
        assert!(
            execute(
                &[0, 4],
                1,
                false,
                |_| Ok(vec![vec![0.]]),
                values,
                values,
                values,
                &mut Stats::default()
            )
            .is_err()
        );
    }

    /// A ring of sixteen lanes (ADR 0084), the most the laboratory has: one expert on each, the statistics count sixteen owners and a lane past the last is refused.
    #[test]
    fn a_ring_of_sixteen_lanes_runs_one_expert_on_each_and_reports_sixteen_owners() {
        use std::cell::RefCell;
        // A layer sends eight experts: these land on eight different lanes of the sixteen.
        let ids: Vec<usize> = vec![1, 6, 11, 16, 21, 26, 31, 36];
        let lanes: Vec<usize> = ids.iter().map(|id| lane_n(*id, 16)).collect();
        assert_eq!(lanes, [1, 6, 11, 0, 5, 10, 15, 4]);
        let pending = RefCell::new(vec![None; 16]);
        let mut stats = Stats::default();
        let rows = execute_assigned_n(
            &ids,
            &lanes,
            16,
            1,
            |group| group,
            |lane, job| {
                pending.borrow_mut()[lane] = Some(job);
                Ok(())
            },
            |lane| {
                let job = pending.borrow_mut()[lane].take().unwrap();
                Ok((values(&job), 0.5))
            },
            |_, job| (values(&job), 0.25),
            &mut stats,
        )
        .unwrap();
        assert_eq!(
            rows,
            ids.iter().map(|id| vec![*id as f32]).collect::<Vec<_>>()
        );
        assert_eq!(stats.owners, 16);
        let used: Vec<usize> = (0..16)
            .filter(|lane| stats.lane_calls[*lane] == 1)
            .collect();
        assert_eq!(used, [0, 1, 4, 5, 6, 10, 11, 15]);
        assert_eq!(stats.lane_calls[..16].iter().sum::<usize>(), 8);
        let report = stats.report();
        assert_eq!(report["max_lanes"], 16);
        assert_eq!(report["max_helper_threads"], 15);
        assert_eq!(report["lane_calls"].as_array().unwrap().len(), 16);
        let never = |_: usize, _: Vec<usize>| -> Result<()> { panic!("asked") };
        let mut past = lanes.clone();
        past[7] = 16;
        for (lanes, owners) in [(past, 16), (lanes.clone(), MAX_LANES + 1)] {
            assert!(
                execute_assigned_n(
                    &ids,
                    &lanes,
                    owners,
                    1,
                    |group| group,
                    never,
                    |_| panic!("collected"),
                    |_, _| panic!("run here"),
                    &mut Stats::default(),
                )
                .is_err()
            );
        }
    }

    /// A ring of eight lanes (ADR 0083): one expert on each, the statistics count eight owners, and a lane outside the ring is refused.
    #[test]
    fn a_ring_of_eight_lanes_runs_one_expert_on_each_and_reports_eight_owners() {
        use std::cell::RefCell;
        let ids = [0, 1, 2, 3, 4, 5, 6, 7];
        let lanes: Vec<usize> = ids.iter().map(|id| lane_n(*id, 8)).collect();
        assert_eq!(lanes, ids);
        let pending = RefCell::new(vec![None; 8]);
        let mut stats = Stats::default();
        let rows = execute_assigned_n(
            &ids,
            &lanes,
            8,
            1,
            |group| group,
            |lane, job| {
                pending.borrow_mut()[lane] = Some(job);
                Ok(())
            },
            |lane| {
                let job = pending.borrow_mut()[lane].take().unwrap();
                Ok((values(&job), 0.5))
            },
            |_, job| (values(&job), 0.25),
            &mut stats,
        )
        .unwrap();
        assert_eq!(
            rows,
            ids.iter().map(|id| vec![*id as f32]).collect::<Vec<_>>()
        );
        assert_eq!((stats.owners, stats.four_lane_groups), (8, 1));
        assert_eq!(stats.lane_calls[..8], [1; 8]);
        assert_eq!(stats.busiest_layers[1], 1);
        let report = stats.report();
        assert_eq!(report["max_lanes"], 8);
        assert_eq!(report["max_helper_threads"], 7);
        assert_eq!(report["lane_calls"].as_array().unwrap().len(), 8);
        assert_eq!(report["lane_ms"].as_array().unwrap().len(), 8);
        // A lane outside the ring, a lane list of another length and a ring bigger than the laboratory has are refused before anything is asked.
        let never = |_: usize, _: Vec<usize>| -> Result<()> { panic!("asked") };
        for (lanes, owners) in [
            (vec![0, 1, 2, 3, 4, 5, 6, 8], 8),
            (vec![0, 1], 8),
            (vec![0, 1, 2, 3, 4, 5, 6, 7], 0),
            (vec![0, 1, 2, 3, 4, 5, 6, 7], MAX_LANES + 1),
        ] {
            assert!(
                execute_assigned_n(
                    &ids,
                    &lanes,
                    owners,
                    1,
                    |group| group,
                    never,
                    |_| panic!("collected"),
                    |_, _| panic!("run here"),
                    &mut Stats::default(),
                )
                .is_err()
            );
        }
        // The four-owner report is still four.
        let mut four = Stats::default();
        execute(&ids, 1, false, values, values, values, values, &mut four).unwrap();
        assert_eq!(four.report()["max_lanes"], 4);
        assert_eq!(four.report()["lane_calls"].as_array().unwrap().len(), 4);
    }

    /// The second copies of a ring of eight (ADR 0083): the assignment wraps around the ring and is as balanced as any assignment can be.
    #[test]
    fn with_the_second_copies_of_a_ring_of_eight_the_assignment_is_the_most_balanced_there_is() {
        // Eight experts that all have lane 0 as their primary: alone they pile up on it, with the next lane they split in two.
        let ids = [0, 8, 16, 24, 32, 40, 48, 56];
        let alone = assign_n(&ids, 8, |lane, id| lane == id % 8).unwrap();
        assert!(alone.iter().all(|l| *l == 0));
        let twice = assign_n(&ids, 8, |_, _| true).unwrap();
        assert_eq!(twice.iter().filter(|l| **l == 0).count(), 4);
        assert_eq!(twice.iter().filter(|l| **l == 1).count(), 4);
        // The second owner of lane 7 is lane 0: the ring closes.
        let wrap = assign_n(&[7, 15, 23], 8, |_, _| true).unwrap();
        assert!(wrap.iter().all(|l| *l == 7 || *l == 0));
        assert_eq!(wrap.iter().filter(|l| **l == 0).count(), 1);
        // An expert that no lane may serve is an error.
        assert!(assign_n(&[3], 8, |_, _| false).is_err());
        assert!(assign_n(&[3], 0, |_, _| true).is_err());
        // Against every way of giving each expert one of its two lanes, on 300 layers chosen by a fixed sequence.
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..300 {
            let mut ids: Vec<usize> = Vec::new();
            while ids.len() < 8 {
                let id = (next() % 64) as usize;
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            ids.sort_unstable();
            let lanes = assign_n(&ids, 8, |_, _| true).unwrap();
            let mut load = [0_usize; 8];
            for l in &lanes {
                load[*l] += 1;
            }
            let got = *load.iter().max().unwrap();
            let mut best = usize::MAX;
            for mask in 0..(1_u32 << 8) {
                let mut load = [0_usize; 8];
                for (i, id) in ids.iter().enumerate() {
                    load[(id % 8 + ((mask >> i) & 1) as usize) % 8] += 1;
                }
                best = best.min(*load.iter().max().unwrap());
            }
            assert_eq!(got, best, "{ids:?}");
            assert!(
                lanes
                    .iter()
                    .zip(&ids)
                    .all(|(l, id)| *l == id % 8 || *l == (id % 8 + 1) % 8)
            );
        }
    }

    fn group(expert: usize, tokens: &[usize]) -> TokenGroup {
        TokenGroup {
            expert,
            tokens: tokens.to_vec(),
        }
    }
    /// The value of token `t` of expert `e`: distinguishes both.
    fn serve_groups(job: &[(usize, usize)]) -> Result<Vec<Vec<f32>>> {
        Ok(job
            .iter()
            .map(|&(expert, tokens)| {
                (0..tokens)
                    .flat_map(|t| [expert as f32 * 100. + t as f32, 0.5])
                    .collect()
            })
            .collect())
    }
    fn job_of(groups: &[TokenGroup], members: &[usize]) -> Vec<(usize, usize)> {
        members
            .iter()
            .map(|&i| (groups[i].expert, groups[i].tokens.len()))
            .collect()
    }
    #[test]
    fn groups_of_a_pass_go_to_the_owners_of_their_experts_and_come_back_in_order() {
        let groups = [
            group(0, &[0, 2]),
            group(1, &[1]),
            group(18, &[0, 1, 2]),
            group(19, &[2]),
            group(37, &[0, 1]),
            group(40, &[1]),
        ];
        let lanes = assign_groups_n(&groups, 16, |_, _| true).unwrap();
        // 0 -> 0, 1 -> 1, 18 -> 2, 19 -> 3, 37 -> 5, 40 -> 8 when nothing is crowded.
        assert_eq!(lanes, [0, 1, 2, 3, 5, 8]);
        let mut stats = Stats::default();
        let here_ran: std::cell::RefCell<Vec<usize>> = Default::default();
        let pending: std::cell::RefCell<Vec<Option<Vec<(usize, usize)>>>> =
            std::cell::RefCell::new(vec![None; 16]);
        let out = execute_groups_n(
            &groups,
            &lanes,
            16,
            2,
            |members: &[usize]| job_of(&groups, members),
            |lane, job| {
                pending.borrow_mut()[lane] = Some(job);
                Ok(())
            },
            |lane| {
                let job = pending.borrow_mut()[lane].take().unwrap();
                Ok((serve_groups(&job), 1.))
            },
            |lane, job| {
                here_ran.borrow_mut().push(lane);
                (serve_groups(&job), 1.)
            },
            &mut stats,
        )
        .unwrap();
        for (g, got) in groups.iter().zip(&out) {
            assert_eq!(
                got,
                &serve_groups(&[(g.expert, g.tokens.len())]).unwrap()[0]
            );
        }
        // Lane 0 ran on this thread with its one group; the five others were handed theirs.
        assert_eq!(*here_ran.borrow(), [0]);
        assert_eq!(stats.lane_calls[..16].iter().sum::<usize>(), 6);
        assert_eq!((stats.groups, stats.parallel_groups), (1, 1));
    }
    #[test]
    fn a_crowded_owner_hands_a_group_to_the_next_owner_that_holds_a_replica_and_nothing_else_moves()
    {
        // Three experts of the same owner (ids 3, 19, 35 are lane 3 of 16) with the replica on lane 4 usable.
        let groups = [group(3, &[0, 1]), group(19, &[0]), group(35, &[1, 2])];
        let lanes = assign_groups_n(&groups, 16, |_, _| true).unwrap();
        assert!(lanes.iter().all(|l| *l == 3 || *l == 4));
        assert!(lanes.contains(&3) && lanes.contains(&4), "{lanes:?}");
        // Without a replica to use every group stays at its primary owner.
        let primary = assign_groups_n(&groups, 16, |lane, id| lane == id % 16).unwrap();
        assert_eq!(primary, [3, 3, 3]);
        // An expert nobody may serve is an error.
        assert!(assign_groups_n(&groups, 16, |_, _| false).is_err());
    }
    /// The improved assignment is valid and never worse than the greedy one it starts from, and it is better on the crowded passes of a ring.
    #[test]
    fn the_assignment_of_a_pass_never_loads_the_busiest_owner_more_than_the_greedy_one_and_often_less()
     {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (mut better, mut total) = (0, 0);
        for _ in 0..300 {
            let rows = 1 + (next() % 16) as usize;
            // Each row chooses 8 experts of 128 (every expert of a layer is on owner id % 16 and the next one).
            let mut chosen: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
            for row in 0..rows {
                let mut picked = 0;
                while picked < 8 {
                    let id = (next() % 128) as usize;
                    let entry = chosen.entry(id).or_default();
                    if !entry.contains(&row) {
                        entry.push(row);
                        picked += 1;
                    }
                }
            }
            let groups: Vec<TokenGroup> = chosen
                .iter()
                .map(|(id, tokens)| group(*id, tokens))
                .collect();
            let lanes = assign_groups_n(&groups, 16, |_, _| true).unwrap();
            // The greedy placement alone, for comparison.
            let mut order: Vec<usize> = (0..groups.len()).collect();
            order.sort_by_key(|&i| (std::cmp::Reverse(groups[i].tokens.len()), groups[i].expert));
            let mut greedy_load = [0_usize; MAX_LANES];
            for i in order {
                let primary = lane_n(groups[i].expert, 16);
                let chosen_lane = [primary, (primary + 1) % 16]
                    .into_iter()
                    .min_by_key(|l| (greedy_load[*l], usize::from(*l != primary)))
                    .unwrap();
                greedy_load[chosen_lane] += groups[i].tokens.len() + 1;
            }
            let mut load = [0_usize; MAX_LANES];
            for (g, lane) in groups.iter().zip(&lanes) {
                let primary = lane_n(g.expert, 16);
                assert!(
                    *lane == primary || *lane == (primary + 1) % 16,
                    "a lane that does not hold the expert"
                );
                load[*lane] += g.tokens.len() + 1;
            }
            let (new_max, old_max) = (
                *load.iter().max().unwrap(),
                *greedy_load.iter().max().unwrap(),
            );
            assert!(new_max <= old_max, "{new_max} against {old_max}");
            assert_eq!(
                load.iter().sum::<usize>(),
                greedy_load.iter().sum::<usize>()
            );
            total += 1;
            better += usize::from(new_max < old_max);
        }
        assert!(better > 0, "never better in {total} passes");
    }
    #[test]
    fn a_lane_that_fails_or_misshapes_its_answer_fails_the_step_and_bad_groups_are_refused() {
        let groups = [group(0, &[0]), group(1, &[0, 1])];
        let lanes = [0, 1];
        let mut stats = Stats::default();
        let run = |answer: LaneAnswer, stats: &mut Stats| {
            let answer = std::cell::RefCell::new(Some(answer));
            execute_groups_n(
                &groups,
                &lanes,
                2,
                2,
                |m: &[usize]| job_of(&groups, m),
                |_, _| Ok(()),
                |_| Ok(answer.borrow_mut().take().unwrap()),
                |_, job| (serve_groups(&job), 1.),
                stats,
            )
        };
        assert!(run((Err("owner unreachable".into()), 1.), &mut stats).is_err());
        assert!(run((Ok(vec![vec![0.5; 3]]), 1.), &mut stats).is_err());
        assert!(run((Ok(vec![vec![f32::NAN; 4]]), 1.), &mut stats).is_err());
        assert!(run((Ok(vec![]), 1.), &mut stats).is_err());
        assert!(run((Ok(vec![vec![0.5; 4]]), 1.), &mut stats).is_ok());
        for bad in [
            vec![],
            vec![group(2, &[0]), group(1, &[0])],
            vec![group(2, &[])],
        ] {
            let lanes = vec![0; bad.len()];
            assert!(
                execute_groups_n(
                    &bad,
                    &lanes,
                    2,
                    2,
                    |m: &[usize]| m.to_vec(),
                    |_, _| Ok(()),
                    |_| unreachable!(),
                    |_, _| (Ok(vec![]), 0.),
                    &mut stats
                )
                .is_err()
            );
        }
    }
}
