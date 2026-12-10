//! Bounded two-lane development provider: one local lane and one remote lane.
use super::{Provider, Remote};
use mesh_model::Result;
use serde_json::{Value, json};
use std::time::Instant;

#[derive(Default)]
pub struct Stats {
    groups: usize,
    parallel: usize,
    wall_ms: f64,
    local_ms: f64,
    remote_ms: f64,
}
impl Stats {
    pub fn report(&self) -> Value {
        json!({"groups":self.groups,"parallel_groups":self.parallel,
        "dispatch_wall_ms":self.wall_ms,"local_lane_ms":self.local_ms,"remote_lane_ms":self.remote_ms,
        "configured_max_lanes":2})
    }
}
// Always join the remote job, including returned local errors. No detached work.
fn join_two<L: Send, R: Send>(
    local: impl FnOnce() -> Result<L>,
    remote: impl FnOnce() -> Result<R> + Send,
) -> Result<(L, R)> {
    std::thread::scope(|scope| {
        let job = std::thread::Builder::new()
            .name("mesh-expert-lane".into())
            .spawn_scoped(scope, remote)?;
        let local = local();
        let remote = job.join().map_err(|_| "remote lane panicked")?;
        Ok((local?, remote?))
    })
}
pub fn execute(
    provider: &mut Provider<'_>,
    remote: &mut Remote<'_>,
    layer: usize,
    ids: &[usize],
    input: &[f32],
    stats: &mut Stats,
) -> Result<Vec<Vec<f32>>> {
    if layer >= 16
        || ids.is_empty()
        || ids.len() > 8
        || ids.iter().any(|i| *i >= 64)
        || ids.windows(2).any(|w| w[0] >= w[1])
    {
        return Err("invalid bounded expert group".into());
    }
    let start = Instant::now();
    let local_count = ids.iter().filter(|i| !i.is_multiple_of(2)).count();
    let calls_before = provider.calls[layer].len();
    let mut local = || {
        let clock = Instant::now();
        let results = ids
            .iter()
            .filter(|i| !i.is_multiple_of(2))
            .map(|i| Ok((*i, provider.execute(layer, *i, input)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok((results, clock.elapsed().as_secs_f64() * 1000.))
    };
    let mut remote_job = || {
        let clock = Instant::now();
        let results = ids
            .iter()
            .filter(|i| i.is_multiple_of(2))
            .map(|i| {
                Ok((
                    *i,
                    remote
                        .execute(layer, *i, input)?
                        .ok_or("remote result absent")?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((results, clock.elapsed().as_secs_f64() * 1000.))
    };
    let ((mut local_results, local_ms), (remote_results, remote_ms)) =
        if local_count == 0 || local_count == ids.len() {
            (local()?, remote_job()?)
        } else {
            stats.parallel += 1;
            join_two(local, remote_job)?
        };
    local_results.extend(remote_results);
    local_results.sort_unstable_by_key(|r| r.0);
    if local_results.len() != ids.len()
        || local_results.iter().zip(ids).any(|((id, x), expected)| {
            id != expected || x.len() != input.len() || x.iter().any(|v| !v.is_finite())
        })
    {
        return Err("group result contract violated".into());
    }
    // Preserve the reference dispatch inventory order despite concurrent lane completion.
    provider.calls[layer].truncate(calls_before);
    provider.calls[layer].extend(ids.iter().map(|i| *i as u64));
    stats.groups += 1;
    stats.wall_ms += start.elapsed().as_secs_f64() * 1000.;
    stats.local_ms += local_ms;
    stats.remote_ms += remote_ms;
    Ok(local_results.into_iter().map(|(_, x)| x).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    };
    #[test]
    fn both_lanes_run_and_results_keep_their_roles() {
        let (one_tx, one_rx) = mpsc::sync_channel(1);
        let (two_tx, two_rx) = mpsc::sync_channel(1);
        let timeout = std::time::Duration::from_secs(2);
        let result = join_two(
            || {
                one_tx.send(())?;
                two_rx.recv_timeout(timeout)?;
                Ok(1)
            },
            move || {
                two_tx.send(())?;
                one_rx.recv_timeout(timeout)?;
                Ok(2)
            },
        )
        .unwrap();
        assert_eq!(result, (1, 2));
    }
    #[test]
    fn local_error_still_joins_remote_work() {
        let completed = AtomicBool::new(false);
        let result: Result<((), ())> = join_two(
            || Err("local failed".into()),
            || {
                std::thread::sleep(std::time::Duration::from_millis(20));
                completed.store(true, Ordering::Release);
                Ok(())
            },
        );
        assert!(result.is_err());
        assert!(completed.load(Ordering::Acquire));
    }
    #[test]
    fn remote_panic_is_returned_after_local_completion() {
        let completed = AtomicBool::new(false);
        let result: Result<((), ())> = join_two(
            || {
                completed.store(true, Ordering::Release);
                Ok(())
            },
            || panic!("injected lane panic"),
        );
        assert!(result.is_err());
        assert!(completed.load(Ordering::Acquire));
    }
}
