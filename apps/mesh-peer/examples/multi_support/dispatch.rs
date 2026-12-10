//! Fixed three-lane laboratory dispatcher; at most two joined helper threads.
use mesh_model::Result;
use serde_json::{Value, json};
use std::time::Instant;
type Rows = Vec<(usize, Vec<f32>)>;
#[derive(Default)]
pub struct Stats {
    pub groups: usize,
    pub parallel_groups: usize,
    pub three_lane_groups: usize,
    pub lane_calls: [usize; 3],
    pub lane_ms: [f64; 3],
    pub wall_ms: f64,
}
impl Stats {
    pub fn report(&self) -> Value {
        json!({"groups":self.groups,"parallel_groups":self.parallel_groups,
            "three_lane_groups":self.three_lane_groups,"lane_calls":self.lane_calls,
            "lane_ms":self.lane_ms,"dispatch_wall_ms":self.wall_ms,"max_lanes":3,"max_helper_threads":2})
    }
}
pub fn lane(id: usize) -> usize {
    if id % 2 == 1 {
        0
    } else if id.is_multiple_of(4) {
        1
    } else {
        2
    }
}
fn run_lane(
    ids: &[usize],
    target: usize,
    f: &mut impl FnMut(usize) -> Result<Vec<f32>>,
) -> Result<(Rows, f64)> {
    let start = Instant::now();
    let rows = ids
        .iter()
        .filter(|id| lane(**id) == target)
        .map(|id| Ok((*id, f(*id)?)))
        .collect::<Result<Rows>>()?;
    Ok((rows, start.elapsed().as_secs_f64() * 1000.))
}
pub fn execute(
    ids: &[usize],
    width: usize,
    parallel: bool,
    mut local: impl FnMut(usize) -> Result<Vec<f32>>,
    mut first: impl FnMut(usize) -> Result<Vec<f32>> + Send,
    mut second: impl FnMut(usize) -> Result<Vec<f32>> + Send,
    stats: &mut Stats,
) -> Result<Vec<Vec<f32>>> {
    if ids.is_empty()
        || ids.len() > 8
        || width == 0
        || width > 65536
        || ids.iter().any(|i| *i >= 64)
        || ids.windows(2).any(|w| w[0] >= w[1])
    {
        return Err("invalid bounded three-lane group".into());
    }
    let start = Instant::now();
    let mut counts = [0; 3];
    for id in ids {
        counts[lane(*id)] += 1;
    }
    let active = counts.iter().filter(|n| **n > 0).count();
    let (mut rows, times) = if parallel && active > 1 {
        let (a, b, c) = std::thread::scope(|scope| -> Result<_> {
            let one = std::thread::Builder::new()
                .name("mesh-expert-shard-0".into())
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
            let local_result = run_lane(ids, 0, &mut local);
            // Join both before inspecting any returned error or panic.
            let first_result = one.join();
            let second_result = two.join();
            Ok((
                local_result?,
                first_result.map_err(|_| "first remote lane panicked")??,
                second_result.map_err(|_| "second remote lane panicked")??,
            ))
        })?;
        let mut rows = a.0;
        rows.extend(b.0);
        rows.extend(c.0);
        (rows, [a.1, b.1, c.1])
    } else {
        let mut rows = Vec::new();
        let mut times = [0.; 3];
        for id in ids {
            let target = lane(*id);
            let clock = Instant::now();
            let value = match target {
                0 => local(*id)?,
                1 => first(*id)?,
                _ => second(*id)?,
            };
            times[target] += clock.elapsed().as_secs_f64() * 1000.;
            rows.push((*id, value));
        }
        (rows, times)
    };
    rows.sort_unstable_by_key(|r| r.0);
    if rows.len() != ids.len()
        || rows.iter().zip(ids).any(|((id, x), expected)| {
            id != expected || x.len() != width || x.iter().any(|v| !v.is_finite())
        })
    {
        return Err("three-lane result contract violated".into());
    }
    stats.groups += 1;
    stats.parallel_groups += usize::from(parallel && active > 1);
    stats.three_lane_groups += usize::from(parallel && active == 3);
    for i in 0..3 {
        stats.lane_calls[i] += counts[i];
        stats.lane_ms[i] += times[i];
    }
    stats.wall_ms += start.elapsed().as_secs_f64() * 1000.;
    Ok(rows.into_iter().map(|(_, x)| x).collect())
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    fn value(id: usize) -> Result<Vec<f32>> {
        Ok(vec![id as f32])
    }
    #[test]
    fn serial_and_parallel_preserve_sorted_outputs() {
        let ids = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut a = Stats::default();
        let mut b = Stats::default();
        assert_eq!(
            execute(&ids, 1, false, value, value, value, &mut a).unwrap(),
            execute(&ids, 1, true, value, value, value, &mut b).unwrap()
        );
        assert_eq!(b.lane_calls, [4, 2, 2]);
        assert_eq!(b.three_lane_groups, 1);
    }
    #[test]
    fn three_lanes_rendezvous_concurrently() {
        // Bounded channels avoid an indefinite test hang if concurrency regresses.
        let (a_tx, a_rx) = std::sync::mpsc::sync_channel(1);
        let (b_tx, b_rx) = std::sync::mpsc::sync_channel(1);
        let (c_tx, c_rx) = std::sync::mpsc::sync_channel(1);
        let (d_tx, d_rx) = std::sync::mpsc::sync_channel(1);
        let timeout = std::time::Duration::from_secs(2);
        execute(
            &[0, 1, 2],
            1,
            true,
            |i| {
                a_rx.recv_timeout(timeout)?;
                b_rx.recv_timeout(timeout)?;
                c_tx.send(())?;
                d_tx.send(())?;
                value(i)
            },
            move |i| {
                a_tx.send(())?;
                c_rx.recv_timeout(timeout)?;
                value(i)
            },
            move |i| {
                b_tx.send(())?;
                d_rx.recv_timeout(timeout)?;
                value(i)
            },
            &mut Stats::default(),
        )
        .unwrap();
    }
    #[test]
    fn returned_error_and_remote_panic_still_join_other_lane() {
        for panic in [false, true] {
            let done = AtomicBool::new(false);
            let result = execute(
                &[0, 1, 2],
                1,
                true,
                |_| Err("local error".into()),
                |_| {
                    if panic {
                        panic!("injected")
                    }
                    Err("remote error".into())
                },
                |i| {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    done.store(true, Ordering::Release);
                    value(i)
                },
                &mut Stats::default(),
            );
            assert!(result.is_err());
            assert!(done.load(Ordering::Acquire));
        }
    }
    #[test]
    fn rejects_invalid_admission_before_dispatch_and_malformed_outputs() {
        for ids in [vec![], vec![1, 1], vec![2, 1], vec![64], (0..9).collect()] {
            assert!(
                execute(
                    &ids,
                    1,
                    true,
                    |_| panic!("dispatch"),
                    |_| panic!("dispatch"),
                    |_| panic!("dispatch"),
                    &mut Stats::default()
                )
                .is_err()
            );
        }
        assert!(
            execute(
                &[0, 1, 2],
                1,
                true,
                value,
                |_| Ok(vec![f32::NAN]),
                value,
                &mut Stats::default()
            )
            .is_err()
        );
        assert!(
            execute(
                &[0],
                1,
                true,
                value,
                |_| Ok(vec![]),
                value,
                &mut Stats::default()
            )
            .is_err()
        );
    }
}
