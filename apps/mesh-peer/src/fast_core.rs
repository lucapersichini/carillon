//! Which logical CPU the node's own thread should run on (PERF-192). On a PC with performance and efficiency cores (Intel 12th generation and later, Windows 11) the scheduler puts the node's thread, the one that
//! also does the exchange, on an efficiency core about half of the time as soon as the process has worker threads busy beside it, and an exchange step there takes about twice as long (PERF-189, PERF-191: 68 to
//! 90 us against 39 to 50 on a performance core). Pinning that one thread to a core of the fastest class brings the step back (44 to 56 us with 2 to 4 worker threads); the workers stay free.
//!
//! `fastest_cpus` answers with the logical CPUs of the fastest class of core when the PC has more than one class, none when it has one (nothing to choose) or when the answer is not known (not 64-bit Windows,
//! CPUs beyond the first group of 64). `pin_current_thread` pins the calling thread to one logical CPU. Neither changes what a node computes: only where its thread runs.
use std::io;

/// A core as the system describes it: its efficiency class (higher is faster) and the logical CPUs of group 0 that belong to it, one bit each.
type Core = (u8, u64);

/// The lowest logical CPU of every core of the fastest class and the mask of all that core's logical CPUs, the core that has CPU 0 last and the others in increasing order; empty when every core is of one class
/// (or there is none).
fn fastest_in(cores: &[Core]) -> Vec<(usize, u64)> {
    let Some(best) = cores.iter().map(|c| c.0).max() else {
        return Vec::new();
    };
    if cores.iter().all(|c| c.0 == best) {
        return Vec::new();
    }
    let mut found: Vec<(usize, u64)> = cores
        .iter()
        .filter(|c| c.0 == best && c.1 != 0)
        .map(|c| (c.1.trailing_zeros() as usize, c.1))
        .collect();
    // the core that has logical CPU 0 last: Windows runs most interrupts and deferred calls there, and a thread pinned beside them lost 10 percent of its speed (PERF-192)
    found.sort_by_key(|&(cpu, mask)| (mask & 1 != 0, cpu));
    found
}

/// The cores in a buffer of `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` records of the relationship "processor core" (the layout on 64-bit Windows: relationship `i32`, size `u32`, then flags `u8`,
/// efficiency class `u8`, 20 reserved bytes, the group count `u16` and that many 16-byte group affinities of a mask `u64`, a group `u16` and 6 reserved bytes). Only group 0 is read.
fn parse_cores(buffer: &[u8]) -> Vec<Core> {
    let word = |at: usize, len: usize| buffer.get(at..at + len);
    let mut cores = Vec::new();
    let mut at = 0;
    while let (Some(rel), Some(size)) = (word(at, 4), word(at + 4, 4)) {
        let relationship = i32::from_le_bytes(rel.try_into().unwrap_or_default());
        let size = u32::from_le_bytes(size.try_into().unwrap_or_default()) as usize;
        if size < 8 || at + size > buffer.len() {
            break;
        }
        if relationship == 0
            && let (Some(&class), Some(groups)) = (buffer.get(at + 9), word(at + 30, 2))
        {
            let groups = u16::from_le_bytes(groups.try_into().unwrap_or_default()) as usize;
            for g in 0..groups {
                let base = at + 32 + g * 16;
                if let (Some(mask), Some(group)) = (word(base, 8), word(base + 8, 2)) {
                    let mask = u64::from_le_bytes(mask.try_into().unwrap_or_default());
                    let group = u16::from_le_bytes(group.try_into().unwrap_or_default());
                    if group == 0 {
                        cores.push((class, mask));
                    }
                }
            }
        }
        at += size;
    }
    cores
}

#[cfg(all(windows, target_pointer_width = "64"))]
mod os {
    use std::ffi::c_void;
    use std::io;

    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship: i32,
            buffer: *mut u8,
            length: *mut u32,
        ) -> i32;
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize;
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessAffinityMask(
            process: *mut c_void,
            process_mask: *mut usize,
            system_mask: *mut usize,
        ) -> i32;
        fn SetProcessAffinityMask(process: *mut c_void, mask: usize) -> i32;
    }

    /// The raw records of the processor cores (relationship 0), or `None` if the system does not answer.
    pub fn core_records() -> Option<Vec<u8>> {
        let mut length = 0_u32;
        // SAFETY: a first call with no buffer only reports the length needed (it fails with that purpose); the second call gets a buffer of that length, which the system fills.
        unsafe {
            GetLogicalProcessorInformationEx(0, std::ptr::null_mut(), &mut length);
        }
        if length == 0 || length > 1 << 20 {
            return None;
        }
        let mut buffer = vec![0_u8; length as usize];
        // SAFETY: `buffer` is `length` bytes long and `length` is the size the call is given.
        let ok = unsafe { GetLogicalProcessorInformationEx(0, buffer.as_mut_ptr(), &mut length) };
        if ok == 0 {
            return None;
        }
        buffer.truncate(length as usize);
        Some(buffer)
    }

    /// Takes the logical CPUs of `drop` out of this process's affinity mask (none of its threads may run there afterwards); nothing is done if that would leave the process no CPU.
    pub fn drop_from_process(drop: u64) -> io::Result<()> {
        let (mut process, mut system) = (0_usize, 0_usize);
        // SAFETY: two kernel32 calls: the pseudo-handle of this process and two integers the system fills.
        if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) } == 0 {
            return Err(io::Error::last_os_error());
        }
        let kept = process & !(drop as usize);
        if kept == 0 || kept == process {
            return Ok(());
        }
        // SAFETY: the pseudo-handle of this process and a mask, both by value.
        if unsafe { SetProcessAffinityMask(GetCurrentProcess(), kept) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn pin(cpu: usize) -> io::Result<()> {
        if cpu >= 64 {
            return Err(io::Error::other(
                "only the first 64 logical CPUs can be chosen",
            ));
        }
        // SAFETY: two kernel32 calls: the pseudo-handle of this thread and a mask, both by value.
        if unsafe { SetThreadAffinityMask(GetCurrentThread(), 1_usize << cpu) } == 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
}

#[cfg(not(all(windows, target_pointer_width = "64")))]
mod os {
    use std::io;

    pub fn core_records() -> Option<Vec<u8>> {
        None
    }

    pub fn pin(_cpu: usize) -> io::Result<()> {
        Err(io::Error::other(
            "choosing a core is only done on 64-bit Windows here",
        ))
    }

    pub fn drop_from_process(_drop: u64) -> io::Result<()> {
        Err(io::Error::other(
            "choosing a core is only done on 64-bit Windows here",
        ))
    }
}

/// The lowest logical CPU of each core of the fastest class of this PC and the mask of all that core's logical CPUs, in increasing order of the CPU, when the PC has several classes of core; otherwise (or when
/// the system does not say) empty.
pub fn fastest_cores() -> Vec<(usize, u64)> {
    os::core_records().map_or_else(Vec::new, |records| fastest_in(&parse_cores(&records)))
}

/// The lowest logical CPU of each core of the fastest class (see `fastest_cores`).
pub fn fastest_cpus() -> Vec<usize> {
    fastest_cores().into_iter().map(|(cpu, _)| cpu).collect()
}

/// Pins the calling thread to one logical CPU (it must be one the process is allowed on).
pub fn pin_current_thread(cpu: usize) -> io::Result<()> {
    os::pin(cpu)
}

/// The logical CPUs of a core other than the one named: what a thread that has the core to itself leaves to the others (a hyper-thread sibling that a worker used would slow the pinned thread, measured).
fn siblings(core_mask: u64, cpu: usize) -> u64 {
    core_mask & !(1_u64 << cpu)
}

/// Pins the calling thread to a core of the fastest class where there is one, and keeps the rest of the process off that core's other hyper-threads: the `nth` of the fast cores, counted round (a PC that runs
/// one node asks for 0; a test that runs several nodes on one PC gives each its own). Call it before the process starts its worker threads. Returns the CPU chosen (`Ok(None)`: nothing to choose, nothing done).
pub fn pin_to_fastest_core(nth: usize) -> io::Result<Option<usize>> {
    let cores = fastest_cores();
    let Some(&(cpu, mask)) = cores.get(nth % cores.len().max(1)) else {
        return Ok(None);
    };
    // the process mask first: it resets the threads' masks, so the thread's own is set after
    os::drop_from_process(siblings(mask, cpu))?;
    pin_current_thread(cpu)?;
    Ok(Some(cpu))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record as the system lays it out on 64-bit Windows: one group affinity per `(mask, group)`.
    fn record(class: u8, groups: &[(u64, u16)]) -> Vec<u8> {
        let size = 32 + 16 * groups.len();
        let mut r = vec![0_u8; size];
        r[0..4].copy_from_slice(&0_i32.to_le_bytes());
        r[4..8].copy_from_slice(&(size as u32).to_le_bytes());
        r[9] = class;
        r[30..32].copy_from_slice(&(groups.len() as u16).to_le_bytes());
        for (g, (mask, group)) in groups.iter().enumerate() {
            let at = 32 + 16 * g;
            r[at..at + 8].copy_from_slice(&mask.to_le_bytes());
            r[at + 8..at + 10].copy_from_slice(&group.to_le_bytes());
        }
        r
    }

    #[test]
    fn the_fastest_class_is_chosen_and_a_uniform_pc_chooses_nothing() {
        // an i7-1355U: two P cores of two threads (efficiency class 1), eight E cores (class 0)
        let hybrid = [(1, 0b11), (1, 0b1100), (0, 0x10), (0, 0x20), (0, 0x40)];
        // the core with CPU 0 (where the interrupts go) comes last
        assert_eq!(fastest_in(&hybrid), vec![(2, 0b1100), (0, 0b11)]);
        // the P cores listed after the E cores: the same answer
        let reversed = [(0, 0x10), (0, 0x20), (1, 0b1100), (1, 0b11)];
        assert_eq!(fastest_in(&reversed), vec![(2, 0b1100), (0, 0b11)]);
        // without CPU 0 among them, in increasing order
        assert_eq!(
            fastest_in(&[(1, 0b110000), (1, 0b1100), (0, 0b11)]),
            vec![(2, 0b1100), (4, 0b110000)]
        );
        // what a pinned thread leaves to the others: the core's other hyper-threads go out of the process's mask
        assert_eq!(siblings(0b11, 0), 0b10);
        assert_eq!(siblings(0b1100, 2), 0b1000);
        assert_eq!(siblings(0b1, 0), 0);
        assert!(fastest_in(&[(0, 0b11), (0, 0b1100)]).is_empty());
        assert!(fastest_in(&[(2, 0b1)]).is_empty());
        assert!(fastest_in(&[]).is_empty());
        // a class without any CPU in group 0 gives nothing to pin to
        assert!(fastest_in(&[(1, 0), (0, 0b1)]).is_empty());
    }

    #[test]
    fn records_are_read_with_their_class_and_group_zero_only() {
        let mut buffer = record(1, &[(0b11, 0)]);
        buffer.extend(record(0, &[(0x30, 0)]));
        buffer.extend(record(0, &[(0xFF, 1)]));
        buffer.extend(record(1, &[(0b1100, 0), (0b1, 1)]));
        assert_eq!(
            parse_cores(&buffer),
            vec![(1, 0b11), (0, 0x30), (1, 0b1100)]
        );
        // a record of another relationship is skipped by its size, a cut record stops the reading
        let mut other = record(1, &[(0b1, 0)]);
        other[0..4].copy_from_slice(&1_i32.to_le_bytes());
        other.extend(record(0, &[(0b10, 0)]));
        assert_eq!(parse_cores(&other), vec![(0, 0b10)]);
        assert_eq!(parse_cores(&buffer[..buffer.len() - 5]).len(), 2);
        assert!(parse_cores(&[]).is_empty());
    }

    /// On Windows the answer is a CPU of this PC, and a thread pinned to it is running there.
    #[cfg(all(windows, target_pointer_width = "64"))]
    #[test]
    fn a_thread_pinned_to_the_fastest_core_runs_there() {
        unsafe extern "system" {
            fn GetCurrentProcessorNumber() -> u32;
        }
        let Some(&cpu) = fastest_cpus().first() else {
            return; // a PC with one class of core
        };
        assert!(cpu < 64);
        std::thread::spawn(move || {
            pin_current_thread(cpu).expect("pinned");
            for _ in 0..50 {
                std::thread::yield_now();
                // SAFETY: a kernel32 call without arguments.
                assert_eq!(unsafe { GetCurrentProcessorNumber() } as usize, cpu);
            }
        })
        .join()
        .expect("the thread stayed on its CPU");
    }
}
