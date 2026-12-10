//! The experts of one layer that a pass gives an owner, run side by side on its CPUs (ADR 0100).
//!
//! The experts of a pass are limited by memory, not by the threads (read locally: four threads on one expert are at most about twice one thread). An owner that gets several groups of
//! experts for a layer runs them one after the other, each on four threads, while the same groups on one thread each, side by side, took 0.7 to 0.98 of the time (typically 0.8) when there
//! are three or more of them. This pool does that: the caller is the first worker, up to three parked helpers are the others, the groups are dealt out largest first to the worker with the least
//! to do, and every group runs on one thread. The engine gives the same bits for any number of threads, so the result is the groups run one by one, in the order they came.
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, mpsc};

/// What computes one group: the expert, its rows (`tokens * width` values) and the number of threads it may use.
pub type Compute = dyn Fn(usize, &[f32], usize, usize) -> io::Result<Vec<f32>> + Send + Sync;

static REQUESTS: AtomicU64 = AtomicU64::new(0);
static GROUPS: AtomicU64 = AtomicU64::new(0);
static SIDE: AtomicU64 = AtomicU64::new(0);

/// Counts one request of groups: `groups` of them, run side by side or not.
pub(crate) fn note(groups: usize, side: bool) {
    REQUESTS.fetch_add(1, Ordering::Relaxed);
    GROUPS.fetch_add(groups as u64, Ordering::Relaxed);
    SIDE.fetch_add(u64::from(side), Ordering::Relaxed);
}

/// What this process has served so far: the requests of groups, the groups in them and the requests that ran side by side.
pub fn totals() -> (u64, u64, u64) {
    (
        REQUESTS.load(Ordering::Relaxed),
        GROUPS.load(Ordering::Relaxed),
        SIDE.load(Ordering::Relaxed),
    )
}

/// A helper's share: the groups to run, as `(slot, expert, first value of its rows, tokens)`, over one shared input.
struct Job {
    compute: Arc<Compute>,
    input: Arc<Vec<f32>>,
    width: usize,
    work: Vec<(usize, usize, usize, usize)>,
    reply: mpsc::Sender<Vec<(usize, io::Result<Vec<f32>>)>>,
}

fn run_share(
    compute: &Compute,
    input: &[f32],
    width: usize,
    work: &[(usize, usize, usize, usize)],
) -> Vec<(usize, io::Result<Vec<f32>>)> {
    work.iter()
        .map(|&(slot, expert, at, tokens)| {
            (
                slot,
                compute(expert, &input[at..at + tokens * width], tokens, 1),
            )
        })
        .collect()
}

/// Helper `index`, started on first use and parked between jobs; `None` when the thread could not be started (its share then runs on the caller).
fn helper(index: usize) -> Option<&'static mpsc::Sender<Job>> {
    static HELPERS: [OnceLock<Option<mpsc::Sender<Job>>>; 3] = [const { OnceLock::new() }; 3];
    HELPERS[index]
        .get_or_init(|| {
            let (sender, jobs) = mpsc::channel::<Job>();
            std::thread::Builder::new()
                .name(format!("mesh-group-{index}"))
                .spawn(move || {
                    for job in jobs {
                        let done = run_share(&*job.compute, &job.input, job.width, &job.work);
                        let _ = job.reply.send(done);
                    }
                })
                .ok()
                .map(|_| sender)
        })
        .as_ref()
}

/// Whether the groups of a layer are worth running side by side: three or more, or two small ones. Two groups of many tokens are better on four threads one after the other when the
/// experts are BF16 (read locally: 1.04 of the time side by side against 0.76 to 0.94 for groups of one or two tokens).
pub fn side_by_side(tokens: &[usize]) -> bool {
    match tokens.len() {
        0 | 1 => false,
        2 => tokens.iter().all(|&t| t <= 3),
        _ => true,
    }
}

/// Runs `groups` (`(expert, tokens)`, the rows of all of them one after the other in `input`) on `workers` workers, one thread each; the result holds the rows of every group in the order of
/// `groups`. `workers` is at most 4. Any group that fails fails the call, after every share has reported.
pub fn run(
    compute: &Arc<Compute>,
    input: Arc<Vec<f32>>,
    width: usize,
    groups: &[(usize, usize)],
    workers: usize,
) -> io::Result<Vec<f32>> {
    let workers = workers.clamp(1, 4).min(groups.len());
    // Where each group's rows start in the input and in the result.
    let mut starts = Vec::with_capacity(groups.len());
    let mut at = 0;
    for &(_, tokens) in groups {
        starts.push(at);
        at += tokens * width;
    }
    if input.len() != at {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the rows of the groups do not fill the input",
        ));
    }
    // Largest first to the worker with the least to do (a group counts its tokens and one more for its weights): the same deal for the same groups.
    let mut order: Vec<usize> = (0..groups.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(groups[i].1), i));
    let mut load = vec![0usize; workers];
    let mut shares: Vec<Vec<(usize, usize, usize, usize)>> = vec![Vec::new(); workers];
    for i in order {
        let w = (0..workers).min_by_key(|&w| (load[w], w)).unwrap_or(0);
        load[w] += groups[i].1 + 1;
        shares[w].push((i, groups[i].0, starts[i], groups[i].1));
    }
    let (reply, replies) = mpsc::channel();
    let mut asked = 0;
    let mut mine = Vec::new();
    for (w, share) in shares.into_iter().enumerate() {
        if share.is_empty() {
            continue;
        }
        if w == 0 {
            mine = share;
            continue;
        }
        let job = Job {
            compute: Arc::clone(compute),
            input: Arc::clone(&input),
            width,
            work: share,
            reply: reply.clone(),
        };
        let sent = match helper(w - 1) {
            Some(h) => h.send(job).map_err(|mpsc::SendError(job)| job),
            None => Err(job),
        };
        match sent {
            Ok(()) => asked += 1,
            // A helper that cannot be reached leaves its share to the caller.
            Err(job) => mine.extend(job.work),
        }
    }
    drop(reply);
    let mut done: Vec<Option<io::Result<Vec<f32>>>> = (0..groups.len()).map(|_| None).collect();
    for (slot, result) in run_share(compute.as_ref(), &input, width, &mine) {
        done[slot] = Some(result);
    }
    // Every share asked for is taken before any error is looked at.
    for _ in 0..asked {
        let share = replies
            .recv()
            .map_err(|_| io::Error::other("a group worker stopped"))?;
        for (slot, result) in share {
            done[slot] = Some(result);
        }
    }
    let mut out = Vec::with_capacity(input.len());
    for result in done {
        out.extend(result.ok_or_else(|| io::Error::other("a group was not run"))??);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A group's result: each value is the expert, the token's place in the group and the input value, mixed, so that a wrong order, expert or slice shows.
    fn fake() -> Arc<Compute> {
        Arc::new(|expert, rows, tokens, threads| {
            assert_eq!(threads, 1, "each group runs on one thread");
            assert!(rows.len().is_multiple_of(tokens));
            let width = rows.len() / tokens;
            Ok(rows
                .chunks_exact(width)
                .enumerate()
                .flat_map(|(t, row)| {
                    row.iter()
                        .map(move |x| x * 3. + expert as f32 * 1000. + t as f32)
                })
                .collect())
        })
    }

    fn rows(groups: &[(usize, usize)], width: usize) -> Vec<f32> {
        let total: usize = groups.iter().map(|g| g.1).sum();
        (0..total * width).map(|i| (i % 97) as f32 * 0.5).collect()
    }

    fn one_by_one(
        compute: &Arc<Compute>,
        input: &[f32],
        width: usize,
        groups: &[(usize, usize)],
    ) -> Vec<f32> {
        let mut out = Vec::new();
        let mut at = 0;
        for &(expert, tokens) in groups {
            out.extend(compute(expert, &input[at..at + tokens * width], tokens, 1).unwrap());
            at += tokens * width;
        }
        out
    }

    #[test]
    fn groups_side_by_side_give_the_groups_one_by_one_in_order_for_every_worker_count() {
        let width = 8;
        let compute = fake();
        for groups in [
            vec![(5usize, 1usize)],
            vec![(5, 2), (9, 1)],
            vec![(3, 1), (4, 1), (5, 1)],
            vec![(70, 2), (3, 5), (12, 1), (9, 3), (44, 2)],
            vec![(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1)],
            vec![(8, 16), (9, 16), (10, 1)],
        ] {
            let input = rows(&groups, width);
            let want = one_by_one(&compute, &input, width, &groups);
            for workers in 1..=4 {
                let got = run(&compute, Arc::new(input.clone()), width, &groups, workers).unwrap();
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{groups:?} on {workers} workers"
                );
            }
        }
    }

    #[test]
    fn a_failing_group_fails_the_call_after_every_share_has_reported_and_the_next_call_is_clean() {
        let width = 4;
        let finished = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&finished);
        let compute: Arc<Compute> = Arc::new(move |expert, rows, _tokens, _threads| {
            if expert == 13 {
                return Err(io::Error::other("expert 13 failed"));
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(rows.to_vec())
        });
        let groups = vec![(1usize, 1usize), (13, 1), (2, 1), (3, 1)];
        let input = rows(&groups, width);
        let error = run(&compute, Arc::new(input.clone()), width, &groups, 4).unwrap_err();
        assert!(error.to_string().contains("expert 13"));
        // The three groups that did not fail all ran before the call returned, so no answer is left behind for the next call to read.
        assert_eq!(finished.load(Ordering::SeqCst), 3);
        let fine = vec![(1usize, 1usize), (2, 1), (3, 1)];
        let got = run(&compute, Arc::new(rows(&fine, width)), width, &fine, 4).unwrap();
        assert_eq!(got, rows(&fine, width));
        // Rows that do not fill the groups are refused before anything runs.
        assert!(run(&compute, Arc::new(vec![0.; 3]), width, &fine, 4).is_err());
    }

    #[test]
    fn many_callers_at_once_each_get_their_own_answers() {
        let width = 8;
        let compute = fake();
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..6)
                .map(|caller| {
                    let compute = Arc::clone(&compute);
                    scope.spawn(move || {
                        for round in 0..40 {
                            let groups: Vec<(usize, usize)> = (0..(3 + (round + caller) % 4))
                                .map(|g| (100 * caller + g, 1 + (g + round) % 3))
                                .collect();
                            let input = rows(&groups, width);
                            let want = one_by_one(&compute, &input, width, &groups);
                            let got = run(&compute, Arc::new(input), width, &groups, 4).unwrap();
                            assert_eq!(got, want);
                        }
                    })
                })
                .collect();
            for job in jobs {
                job.join().expect("a caller panicked");
            }
        });
    }

    #[test]
    fn two_groups_are_side_by_side_only_when_small_and_three_or_more_always() {
        assert!(!side_by_side(&[]));
        assert!(!side_by_side(&[4]));
        assert!(side_by_side(&[1, 2]));
        assert!(side_by_side(&[3, 3]));
        assert!(!side_by_side(&[5, 5]));
        assert!(!side_by_side(&[1, 4]));
        assert!(side_by_side(&[9, 9, 9]));
        assert!(side_by_side(&[1, 1, 1, 1, 1]));
    }
}
