//! Worker threads shared by the single-token CPU kernels (dense projections and experts).
use std::sync::OnceLock;

/// The measured sweet spot for dense projections (PERF-092, PERF-093): a third and fourth thread
/// add contention and start-up cost without a consistent gain.
#[allow(dead_code)] // used by the tests and by `faer_cpu`
pub(crate) const DEFAULT_THREADS: usize = 2;

/// Worker threads of the default kernels: at most two, never more than the CPUs this process may
/// use (quota and affinity), so a one-CPU allowance runs the sequential kernel unchanged. The
/// answer is read once.
#[allow(dead_code)] // used by the tests and by `faer_cpu`
pub(crate) fn default_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, DEFAULT_THREADS)
    })
}

/// The expert kernels use every CPU they are given up to four (ADR 0095): the dense projections stay at two because they are limited by
/// memory bandwidth (PERF-097), but the experts of an owner gain 5.3% to 8.2% from four threads with the same bits (PERF-097 to PERF-099) and
/// every campaign since has run them that way. The allowance of CPUs is the contribution limit a person sets; the default never takes more.
#[allow(dead_code)]
pub(crate) const DEFAULT_EXPERT_THREADS: usize = 4;

/// Worker threads of expert execution: at most four, never more than the CPUs this process may use (quota and affinity). Read once.
#[allow(dead_code)]
pub(crate) fn default_expert_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, DEFAULT_EXPERT_THREADS)
    })
}
