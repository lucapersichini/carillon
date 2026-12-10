//! Fixed four-lane laboratory dispatcher for the token groups of a batch of sessions (ADR 0072): the experts
//! that any token of a step chose, each with the tokens that chose it, go to the lane that owns the expert
//! (`expert % 4`, as `dispatch` does for one token); at most three joined helper threads.
use super::dispatch::{Stats, lane};
use mesh_model::{Result, TokenGroup};
use std::time::Instant;

type Part = (Vec<usize>, Vec<Vec<f32>>, f64);

/// The groups of lane `target` go to `f` together, in order; it returns the rows of each group's tokens. A lane
/// with no group is not called and takes no time.
fn run_lane(
    groups: &[TokenGroup],
    target: usize,
    f: &mut impl FnMut(&[&TokenGroup]) -> Result<Vec<Vec<f32>>>,
) -> Result<Part> {
    let mine: Vec<usize> = (0..groups.len())
        .filter(|&i| lane(groups[i].expert) == target)
        .collect();
    if mine.is_empty() {
        return Ok((mine, Vec::new(), 0.));
    }
    let chosen: Vec<&TokenGroup> = mine.iter().map(|&i| &groups[i]).collect();
    let start = Instant::now();
    let values = f(&chosen)?;
    if values.len() != chosen.len() {
        return Err("lane result count mismatch".into());
    }
    Ok((mine, values, start.elapsed().as_secs_f64() * 1000.))
}

/// One output per group, in the order of `groups`, each `tokens * width` values. A lane that fails, panics or
/// returns another shape fails the step.
#[allow(clippy::too_many_arguments)]
pub fn execute(
    groups: &[TokenGroup],
    width: usize,
    parallel: bool,
    mut local: impl FnMut(&[&TokenGroup]) -> Result<Vec<Vec<f32>>>,
    mut first: impl FnMut(&[&TokenGroup]) -> Result<Vec<Vec<f32>>> + Send,
    mut second: impl FnMut(&[&TokenGroup]) -> Result<Vec<Vec<f32>>> + Send,
    mut third: impl FnMut(&[&TokenGroup]) -> Result<Vec<Vec<f32>>> + Send,
    stats: &mut Stats,
) -> Result<Vec<Vec<f32>>> {
    if groups.is_empty()
        || groups.len() > 64
        || width == 0
        || groups.iter().any(|g| g.expert >= 64 || g.tokens.is_empty())
        || groups.windows(2).any(|w| w[0].expert >= w[1].expert)
    {
        return Err("invalid bounded four-lane token groups".into());
    }
    let start = Instant::now();
    let mut counts = [0; 4];
    for g in groups {
        counts[lane(g.expert)] += 1;
    }
    let active = counts.iter().filter(|n| **n > 0).count();
    let parts: [Part; 4] = if parallel && active > 1 {
        std::thread::scope(|scope| -> Result<_> {
            let one = std::thread::Builder::new()
                .name("mesh-token-shard-1".into())
                .spawn_scoped(scope, || run_lane(groups, 1, &mut first))?;
            let two = match std::thread::Builder::new()
                .name("mesh-token-shard-2".into())
                .spawn_scoped(scope, || run_lane(groups, 2, &mut second))
            {
                Ok(job) => job,
                Err(error) => {
                    let _ = one.join();
                    return Err(error.into());
                }
            };
            let three = match std::thread::Builder::new()
                .name("mesh-token-shard-3".into())
                .spawn_scoped(scope, || run_lane(groups, 3, &mut third))
            {
                Ok(job) => job,
                Err(error) => {
                    let _ = one.join();
                    let _ = two.join();
                    return Err(error.into());
                }
            };
            let own = run_lane(groups, 0, &mut local);
            // Join every helper before inspecting any returned error or panic.
            let (a, b, c) = (one.join(), two.join(), three.join());
            Ok([
                own?,
                a.map_err(|_| "first remote lane panicked")??,
                b.map_err(|_| "second remote lane panicked")??,
                c.map_err(|_| "third remote lane panicked")??,
            ])
        })?
    } else {
        [
            run_lane(groups, 0, &mut local)?,
            run_lane(groups, 1, &mut first)?,
            run_lane(groups, 2, &mut second)?,
            run_lane(groups, 3, &mut third)?,
        ]
    };
    let mut results: Vec<Option<Vec<f32>>> = vec![None; groups.len()];
    for (target, (indices, values, ms)) in parts.into_iter().enumerate() {
        stats.lane_ms[target] += ms;
        for (i, value) in indices.into_iter().zip(values) {
            if value.len() != groups[i].tokens.len() * width || value.iter().any(|v| !v.is_finite())
            {
                return Err("four-lane token result contract violated".into());
            }
            results[i] = Some(value);
        }
    }
    stats.groups += 1;
    stats.parallel_groups += usize::from(parallel && active > 1);
    stats.four_lane_groups += usize::from(parallel && active == 4);
    for (calls, count) in stats.lane_calls.iter_mut().zip(counts) {
        *calls += count;
    }
    stats.wall_ms += start.elapsed().as_secs_f64() * 1000.;
    results
        .into_iter()
        .map(|r| r.ok_or_else(|| "four-lane token group lost".into()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn group(expert: usize, tokens: &[usize]) -> TokenGroup {
        TokenGroup {
            expert,
            tokens: tokens.to_vec(),
        }
    }
    /// The value of token `t` of expert `e`: distinguishes both.
    fn serve(groups: &[&TokenGroup]) -> Result<Vec<Vec<f32>>> {
        Ok(groups
            .iter()
            .map(|g| {
                g.tokens
                    .iter()
                    .flat_map(|&t| [g.expert as f32 * 100. + t as f32, 0.5])
                    .collect()
            })
            .collect())
    }
    #[test]
    fn groups_reach_the_lane_of_their_expert_and_come_back_in_order() {
        let groups = [
            group(0, &[0, 2]),
            group(1, &[1]),
            group(2, &[0, 1, 2]),
            group(3, &[2]),
            group(5, &[0, 1]),
            group(6, &[1]),
        ];
        for parallel in [false, true] {
            let mut stats = Stats::default();
            let out =
                execute(&groups, 2, parallel, serve, serve, serve, serve, &mut stats).unwrap();
            assert_eq!(out.len(), groups.len());
            for (g, rows) in groups.iter().zip(&out) {
                assert_eq!(rows, &serve(&[g]).unwrap()[0]);
            }
            // Lanes: 0 -> {0}, 1 -> {1, 5}, 2 -> {2, 6}, 3 -> {3}.
            assert_eq!(stats.lane_calls[..4], [1, 2, 2, 1]);
            assert_eq!(stats.four_lane_groups, usize::from(parallel));
        }
    }
    #[test]
    fn a_lane_that_fails_or_misshapes_its_rows_fails_the_step_and_bad_groups_are_refused() {
        let groups = [group(0, &[0]), group(1, &[0, 1])];
        let mut stats = Stats::default();
        let failing =
            |_: &[&TokenGroup]| -> Result<Vec<Vec<f32>>> { Err("owner unreachable".into()) };
        assert!(execute(&groups, 2, true, serve, failing, serve, serve, &mut stats).is_err());
        let short = |g: &[&TokenGroup]| -> Result<Vec<Vec<f32>>> {
            Ok(g.iter().map(|_| vec![0.5; 2]).collect())
        };
        assert!(execute(&groups, 2, true, serve, short, serve, serve, &mut stats).is_err());
        let nonfinite = |g: &[&TokenGroup]| -> Result<Vec<Vec<f32>>> {
            Ok(g.iter()
                .map(|g| vec![f32::NAN; 2 * g.tokens.len()])
                .collect())
        };
        assert!(
            execute(
                &groups, 2, false, nonfinite, serve, serve, serve, &mut stats
            )
            .is_err()
        );
        for bad in [
            vec![],
            vec![group(64, &[0])],
            vec![group(2, &[0]), group(1, &[0])],
            vec![group(2, &[])],
        ] {
            assert!(execute(&bad, 2, true, serve, serve, serve, serve, &mut stats).is_err());
        }
        // A lane with nothing to do is not called.
        let never =
            |_: &[&TokenGroup]| -> Result<Vec<Vec<f32>>> { panic!("no group for this lane") };
        let only_local = [group(0, &[0]), group(4, &[1])];
        execute(&only_local, 2, true, serve, never, never, never, &mut stats).unwrap();
    }
}
