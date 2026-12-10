//! Where a node's threads run, for finding why some machines of a ring compute their experts slower than others (PERF-308), and, for measurements, each role kept on a processor of its own. Linux only: elsewhere
//! nothing is recorded and nothing is moved.
//!
//! The roles: the caller of the kernels (the node's own thread, 0), the parked workers (1 to 3) and the threads of the exchanges (`EXCHANGE`). `note` counts a piece of work of a role where it ran; `take` gives
//! the counts and starts them again. With `set_pinned(true)` a role that calls `apply` goes to its own processor among those the process is allowed on (it needs four): the caller to the first, the first worker
//! to the second, the threads of the exchanges to the third, the other workers to the fourth; with `false` it goes back to all of them. A thread started by a pinned one begins pinned as its starter until it
//! calls `apply`.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Processors counted apart (a higher one is counted with the last).
pub const CPUS: usize = 16;
/// The roles.
pub const ROLES: usize = 5;
/// The role of a thread of the exchanges.
pub const EXCHANGE: usize = 4;

static PINNED: AtomicBool = AtomicBool::new(false);
/// Grows with every change of `PINNED`, so that a thread moves only when something changed.
static CHANGES: AtomicU64 = AtomicU64::new(0);
static PIECES: [AtomicU64; ROLES] = [const { AtomicU64::new(0) }; ROLES];
static BUSY_NS: [AtomicU64; ROLES] = [const { AtomicU64::new(0) }; ROLES];
static ON_CPU: [[AtomicU64; CPUS]; ROLES] = [const { [const { AtomicU64::new(0) }; CPUS] }; ROLES];
/// The processor a thread of the exchanges was last seen on, plus one (0: none yet).
static EXCHANGE_AT: AtomicU64 = AtomicU64::new(0);
/// Pieces of a role that ran on the processor the exchanges were last seen on.
static BESIDE: [AtomicU64; ROLES] = [const { AtomicU64::new(0) }; ROLES];

/// What a role did since the last `take`.
#[derive(Clone, Debug, Default)]
pub struct Role {
    pub pieces: u64,
    pub busy_ns: u64,
    /// Pieces by the processor they ran on.
    pub on_cpu: Vec<u64>,
    /// Pieces that ran on the processor the thread of the exchanges was last seen on.
    pub beside_exchange: u64,
}

#[cfg(target_os = "linux")]
mod os {
    use std::sync::OnceLock;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CpuSet([u64; 16]);

    unsafe extern "C" {
        fn sched_getaffinity(pid: i32, size: usize, set: *mut CpuSet) -> i32;
        fn sched_setaffinity(pid: i32, size: usize, set: *const CpuSet) -> i32;
        fn sched_getcpu() -> i32;
    }

    pub fn current() -> Option<usize> {
        // SAFETY: a call without arguments.
        usize::try_from(unsafe { sched_getcpu() }).ok()
    }

    fn get() -> Option<CpuSet> {
        let mut set = CpuSet([0; 16]);
        // SAFETY: pid 0 is the calling thread; the set and its size are ours.
        (unsafe { sched_getaffinity(0, std::mem::size_of::<CpuSet>(), &mut set) } == 0)
            .then_some(set)
    }

    /// The processors the process was allowed on before anything was moved.
    pub fn allowed() -> &'static [usize] {
        static ALLOWED: OnceLock<Vec<usize>> = OnceLock::new();
        ALLOWED.get_or_init(|| {
            get().map_or_else(Vec::new, |set| {
                (0..1024)
                    .filter(|&c| set.0[c / 64] & (1 << (c % 64)) != 0)
                    .collect()
            })
        })
    }

    /// Lets the calling thread run on `cpus` only.
    pub fn run_on(cpus: &[usize]) -> bool {
        let mut set = CpuSet([0; 16]);
        for &c in cpus.iter().filter(|&&c| c < 1024) {
            set.0[c / 64] |= 1 << (c % 64);
        }
        // SAFETY: pid 0 is the calling thread; the set and its size are ours.
        unsafe { sched_setaffinity(0, std::mem::size_of::<CpuSet>(), &set) == 0 }
    }
}

#[cfg(not(target_os = "linux"))]
mod os {
    pub fn current() -> Option<usize> {
        None
    }

    pub fn allowed() -> &'static [usize] {
        &[]
    }

    pub fn run_on(_cpus: &[usize]) -> bool {
        false
    }
}

/// The processors the process may run on (empty where it is not known).
pub fn allowed() -> &'static [usize] {
    os::allowed()
}

/// For measurements: each role on a processor of its own (`true`) or wherever the system puts it (`false`, the default). Threads move at their next `apply`.
pub fn set_pinned(on: bool) {
    // the processors allowed are read before anything is moved
    let _ = os::allowed();
    if PINNED.swap(on, Relaxed) != on {
        CHANGES.fetch_add(1, Relaxed);
    }
}

/// The processor of a role among the `allowed` ones when pinned; `None` with fewer than four.
fn place(role: usize, allowed: &[usize]) -> Option<usize> {
    let k = match role {
        0 => 0,
        1 => 1,
        EXCHANGE => 2,
        _ => 3,
    };
    if allowed.len() < 4 {
        None
    } else {
        allowed.get(k).copied()
    }
}

thread_local! {
    /// The role and the change this thread last moved for.
    static MOVED: std::cell::Cell<(usize, u64)> = const { std::cell::Cell::new((usize::MAX, 0)) };
}

/// Puts the calling thread where its role stands now; nothing is done when nothing changed since it last asked, or when nothing was ever pinned. A thread of the exchanges also says where it is.
pub fn apply(role: usize) {
    let changes = CHANGES.load(Relaxed);
    if changes != 0 && MOVED.get() != (role, changes) {
        let allowed = os::allowed();
        match place(role, allowed).filter(|_| PINNED.load(Relaxed)) {
            Some(cpu) => os::run_on(&[cpu]),
            None => os::run_on(allowed),
        };
        MOVED.set((role, changes));
    }
    if role == EXCHANGE
        && let Some(cpu) = os::current()
    {
        EXCHANGE_AT.store(cpu as u64 + 1, Relaxed);
    }
}

/// Counts a piece of work of `role` that began at `since` and ends now, where it runs.
pub fn note(role: usize, since: Instant) {
    let Some(cpu) = os::current() else { return };
    let role = role.min(ROLES - 1);
    PIECES[role].fetch_add(1, Relaxed);
    BUSY_NS[role].fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
    ON_CPU[role][cpu.min(CPUS - 1)].fetch_add(1, Relaxed);
    if role == EXCHANGE {
        EXCHANGE_AT.store(cpu as u64 + 1, Relaxed);
    } else if EXCHANGE_AT.load(Relaxed) == cpu as u64 + 1 {
        BESIDE[role].fetch_add(1, Relaxed);
    }
}

/// What every role did since the last call, and starts again.
pub fn take() -> Vec<Role> {
    EXCHANGE_AT.store(0, Relaxed);
    (0..ROLES)
        .map(|r| Role {
            pieces: PIECES[r].swap(0, Relaxed),
            busy_ns: BUSY_NS[r].swap(0, Relaxed),
            on_cpu: ON_CPU[r].iter().map(|c| c.swap(0, Relaxed)).collect(),
            beside_exchange: BESIDE[r].swap(0, Relaxed),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_role_has_its_processor_where_there_are_four() {
        let four = [2, 3, 5, 7];
        assert_eq!(
            [0, 1, 2, 3, EXCHANGE].map(|r| place(r, &four)),
            [Some(2), Some(3), Some(7), Some(7), Some(5)]
        );
        assert_eq!(place(0, &four[..3]), None);
    }

    /// On Linux a thread pinned as the exchanges runs on that role's processor and is counted there, and unpinned it may run everywhere again; elsewhere nothing happens.
    #[test]
    fn a_pinned_thread_runs_on_its_processor() {
        let allowed = allowed().to_vec();
        set_pinned(true);
        std::thread::spawn(move || {
            apply(EXCHANGE);
            let mark = Instant::now();
            note(EXCHANGE, mark);
            if cfg!(target_os = "linux") && allowed.len() >= 4 {
                assert_eq!(os::current(), Some(allowed[2]));
            }
        })
        .join()
        .unwrap();
        set_pinned(false);
        std::thread::spawn(|| apply(0)).join().unwrap();
        let _ = take();
    }
}
