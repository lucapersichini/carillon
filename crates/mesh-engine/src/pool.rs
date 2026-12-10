//! Parked worker threads for the squared-ReLU expert kernels (ADR 0100, PERF-187).
use std::sync::OnceLock;

/// The threads the kernels may use at most (the caller and the parked workers): the PC's logical CPUs, at least four (the cap of ADR 0095) and at most eight.
pub(crate) fn max_parts() -> usize {
    static PARTS: OnceLock<usize> = OnceLock::new();
    *PARTS.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .clamp(4, 8)
    })
}

type Job = Box<dyn FnOnce() + Send>;

/// How long a worker (and the caller waiting for a worker) spins for the next thing before it sleeps: experts follow each other within a fraction of a millisecond, and waking a sleeping thread costs
/// tens of microseconds on the machines measured (PERF-187), so a worker that has just finished stays hot for a while; after this much idle time it parks and costs nothing.
const SPIN_MICROS: u64 = 200;

static SPIN_NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(SPIN_MICROS);

/// For measurements: how long the pool's threads spin before they sleep, in microseconds (`None`: the 200 they take by themselves); for the whole process.
pub fn set_spin(micros: Option<u64>) {
    SPIN_NOW.store(
        micros.unwrap_or(SPIN_MICROS),
        std::sync::atomic::Ordering::Relaxed,
    );
}

fn spin() -> std::time::Duration {
    std::time::Duration::from_micros(SPIN_NOW.load(std::sync::atomic::Ordering::Relaxed))
}

fn next_job(jobs: &std::sync::mpsc::Receiver<Job>) -> Option<Job> {
    let until = std::time::Instant::now() + spin();
    loop {
        match jobs.try_recv() {
            Ok(job) => return Some(job),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => return None,
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
        if std::time::Instant::now() >= until {
            break;
        }
        std::hint::spin_loop();
    }
    jobs.recv().ok()
}

/// The result of a part: spun for like a job, then waited for.
fn result_of<R>(receiver: &std::sync::mpsc::Receiver<R>) -> Option<R> {
    let until = std::time::Instant::now() + spin();
    loop {
        match receiver.try_recv() {
            Ok(result) => return Some(result),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => return None,
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
        if std::time::Instant::now() >= until {
            break;
        }
        std::hint::spin_loop();
    }
    receiver.recv().ok()
}

/// Parked worker threads for the squared-ReLU expert kernels (PERF-187): started on first use, one fewer than `max_parts` (the caller runs the first part). Starting a thread costs 60 to 200 us,
/// a tenth to a fifth of an expert; a parked worker is only woken.
fn workers() -> &'static [std::sync::mpsc::Sender<Job>] {
    static WORKERS: OnceLock<Vec<std::sync::mpsc::Sender<Job>>> = OnceLock::new();
    WORKERS.get_or_init(|| {
        (0..max_parts() - 1)
            .filter_map(|i| {
                let (sender, jobs) = std::sync::mpsc::channel::<Job>();
                std::thread::Builder::new()
                    .name(format!("mesh-expert-{i}"))
                    .spawn(move || {
                        while let Some(job) = next_job(&jobs) {
                            // where this worker stands (`cores`: nothing unless a measurement pins)
                            crate::cores::apply(i + 1);
                            job();
                        }
                    })
                    .ok()
                    .map(|_| sender)
            })
            .collect()
    })
}

/// Hands `job` to parked worker number `index` (0 to 2) and returns at once, without waiting for it: the worker runs it before the next thing it is given (PERF-196: reading the weights of the next layer into its
/// core's cache while the node's own thread is busy with the exchange). False if there is no such worker or it cannot be reached.
pub(crate) fn run_on_worker(index: usize, job: impl FnOnce() + Send + 'static) -> bool {
    workers()
        .get(index)
        .is_some_and(|worker| worker.send(Box::new(job)).is_ok())
}

/// Runs `f(0)`, ..., `f(parts - 1)` (at most `max_parts` parts): part 0 on the caller, the others on parked workers, and returns the results in order. A worker that cannot be reached (or panicked) leaves its part to the
/// caller, so the answer is always complete; what `f` returns for a part must not depend on which thread ran it.
pub(crate) fn run_parts<R: Send + 'static>(
    parts: usize,
    f: std::sync::Arc<dyn Fn(usize) -> R + Send + Sync>,
) -> Vec<R> {
    let parts = parts.clamp(1, max_parts());
    let pool = workers();
    let mut pending = Vec::with_capacity(parts - 1);
    for t in 1..parts {
        let (reply, receiver) = std::sync::mpsc::sync_channel(1);
        let part = f.clone();
        let sent = pool.get(t - 1).is_some_and(|worker| {
            worker
                .send(Box::new(move || {
                    let began = std::time::Instant::now();
                    let result = part(t);
                    crate::cores::note(t, began);
                    let _ = reply.send(result);
                }))
                .is_ok()
        });
        pending.push((t, sent.then_some(receiver)));
    }
    let began = std::time::Instant::now();
    let mut results = vec![f(0)];
    crate::cores::note(0, began);
    for (t, receiver) in pending {
        results.push(match receiver.and_then(|r| result_of(&r)) {
            Some(result) => result,
            None => f(t),
        });
    }
    results
}

/// What the threads of one `run_stealing` share: a cursor on each thread's own chunks, the results by chunk and how many chunks are done.
struct Stealing<R> {
    cursors: Vec<std::sync::atomic::AtomicUsize>,
    slots: std::sync::Mutex<Vec<Option<R>>>,
    done: std::sync::atomic::AtomicUsize,
}

/// One thread's share of a `run_stealing`: its own chunks in order, then whatever the other threads have not started (the thread after it first), so that a thread that is slow, or late, or not there leaves its chunks to the others.
fn steal_work<R>(
    me: usize,
    threads: usize,
    per: usize,
    shared: &Stealing<R>,
    f: &(dyn Fn(usize) -> R + Send + Sync),
) {
    use std::sync::atomic::Ordering;
    for step in 0..threads {
        let victim = (me + step) % threads;
        loop {
            let k = shared.cursors[victim].fetch_add(1, Ordering::AcqRel);
            if k >= per {
                break;
            }
            let c = victim * per + k;
            // a panicking chunk is left to the caller (which runs it again and so panics where it can be seen) instead of leaving the caller waiting for ever
            let began = std::time::Instant::now();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(c))).ok();
            crate::cores::note(me, began);
            if let Ok(mut slots) = shared.slots.lock() {
                slots[c] = result;
            }
            shared.done.fetch_add(1, Ordering::Release);
        }
    }
}

/// Runs `f(c)` for every chunk `c` of `0..threads * per_thread` and returns the results in the order of `c`: thread `t` (the caller is 0, parked worker `t - 1` the others) takes chunks `t * per_thread..(t + 1) * per_thread` in
/// order and, when they are done, the chunks the other threads have not started. On cores of equal speed every thread keeps to its own part (what `run_parts` gave); on cores of different speeds (performance and efficiency
/// cores) the fast ones finish the slow ones' parts instead of waiting for them (PERF-202). The caller waits for the chunks, not for the workers: a worker busy with something else, or late, costs nothing. What `f` returns for a
/// chunk must not depend on which thread ran it.
pub(crate) fn run_stealing<R: Send + 'static>(
    threads: usize,
    per_thread: usize,
    f: std::sync::Arc<dyn Fn(usize) -> R + Send + Sync>,
) -> Vec<R> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let threads = threads.clamp(1, max_parts());
    let per = per_thread.max(1);
    let total = threads * per;
    let shared = std::sync::Arc::new(Stealing {
        cursors: (0..threads).map(|_| AtomicUsize::new(0)).collect(),
        slots: std::sync::Mutex::new((0..total).map(|_| None).collect()),
        done: AtomicUsize::new(0),
    });
    let pool = workers();
    for t in 1..threads {
        if let Some(worker) = pool.get(t - 1) {
            let (shared, f) = (shared.clone(), f.clone());
            let _ = worker.send(Box::new(move || steal_work(t, threads, per, &shared, &*f)));
        }
    }
    steal_work(0, threads, per, &shared, &*f);
    // every chunk has been claimed; the ones another thread is still running are waited for
    let until = std::time::Instant::now() + spin();
    while shared.done.load(Ordering::Acquire) < total {
        if std::time::Instant::now() >= until {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
    let mut slots = shared.slots.lock().expect("the chunks' results");
    (0..total)
        .map(|c| match slots[c].take() {
            Some(result) => result,
            None => f(c),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every chunk runs exactly once and the results come back in the order of the chunks, for any number of threads and chunks (more threads than the pool has are cut to what it has).
    #[test]
    fn every_chunk_runs_once_and_the_results_are_in_order() {
        for threads in [1, 2, 3, 4, 8, 16] {
            for per in [1, 2, 4, 5] {
                let total = threads.clamp(1, max_parts()) * per;
                let calls: Arc<Vec<AtomicUsize>> =
                    Arc::new((0..total).map(|_| AtomicUsize::new(0)).collect());
                let seen = calls.clone();
                let got = run_stealing(
                    threads,
                    per,
                    Arc::new(move |c: usize| {
                        seen[c].fetch_add(1, Ordering::SeqCst);
                        c * 3 + 1
                    }),
                );
                assert_eq!(
                    got,
                    (0..total).map(|c| c * 3 + 1).collect::<Vec<_>>(),
                    "{threads} threads, {per} chunks each"
                );
                assert!(
                    calls.iter().all(|n| n.load(Ordering::SeqCst) == 1),
                    "{threads} threads, {per} chunks each: a chunk ran twice or not at all"
                );
            }
        }
    }

    /// A worker that is busy with something else (or late) costs the call nothing: its chunks are taken by the caller, which waits for the chunks and not for the worker.
    #[test]
    fn a_busy_worker_leaves_its_chunks_to_the_others() {
        let (started, release) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let (s2, r2) = (started.clone(), release.clone());
        assert!(run_on_worker(0, move || {
            s2.store(1, Ordering::SeqCst);
            while r2.load(Ordering::SeqCst) == 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }));
        while started.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        let t0 = std::time::Instant::now();
        let got = run_stealing(2, 4, Arc::new(|c: usize| c));
        let took = t0.elapsed();
        release.store(1, Ordering::SeqCst);
        assert_eq!(got, (0..8).collect::<Vec<_>>());
        assert!(
            took < std::time::Duration::from_millis(500),
            "waited {took:?} for a busy worker"
        );
    }

    /// A chunk that panics on a worker is run again by the caller (so the panic is seen where it can be handled) and the call does not wait for ever.
    #[test]
    fn a_panicking_chunk_on_a_worker_does_not_hang_the_call() {
        let main = std::thread::current().id();
        let result = std::panic::catch_unwind(|| {
            run_stealing(
                2,
                2,
                Arc::new(move |c: usize| {
                    if std::thread::current().id() != main && c == 2 {
                        panic!("a worker's chunk");
                    }
                    c
                }),
            )
        });
        // chunk 2 is the first of worker 1's own chunks: if a worker ran it the caller reran it and got the value; if the caller ran it, nothing panicked
        assert_eq!(
            result.expect("the caller reruns a failed chunk"),
            vec![0, 1, 2, 3]
        );
    }
}
