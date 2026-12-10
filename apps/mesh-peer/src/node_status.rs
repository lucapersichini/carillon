//! A NODE'S STATUS LINE (roadmap R4.2): what the administration screen shows of a PC's node beyond its place and its files: the memory the node program holds, the messages of its links and how many had to be sent again,
//! and the drafts the model read and took. The node writes one line of its log every `EVERY` (a few words of text, so it costs the ring nothing it could measure here: it is not measured), and the supervisor
//! of the same PC reads it from the log, as it reads the lines that say how far the node is (`supervisor::run`), and tells the others with its beats (`supervisor::wire`).
//!
//! The line: `node 2: status mem_mb=1709 sent=51234 resent=12 drafts=980 taken=700`. Only the numbers matter to a reader: a line that lacks one of them says nothing.
use crate::udp_link::LinkStats;
use std::time::{Duration, Instant};

/// How often a node says its status (while it works or waits: the loop of a node comes round at least once a second).
pub const EVERY: Duration = Duration::from_secs(5);

/// What a node says of itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NodeStats {
    /// The memory of the node program that is in the PC's RAM now, in MB (10^6 bytes): where the node's files are mapped it includes the pages of them that are resident.
    pub memory_mb: u32,
    /// The messages the node's links sent since the node began, and the times one was sent again after no acknowledgement came in time (a message may be sent again more than once: the second may pass the first).
    pub sent: u64,
    pub resent: u64,
    /// The drafts the model read since the node began, and those it took.
    pub drafts: u64,
    pub taken: u64,
}

impl NodeStats {
    /// From what the node counts: the links' totals, the drafts (read, taken) and the memory held in bytes.
    pub fn of(links: LinkStats, drafts: (u64, u64), memory: Option<u64>) -> Self {
        NodeStats {
            memory_mb: memory.map_or(0, |bytes| {
                u32::try_from(bytes / 1_000_000).unwrap_or(u32::MAX)
            }),
            sent: links.sent,
            resent: links.retransmitted,
            drafts: drafts.0,
            taken: drafts.1,
        }
    }

    /// The line of the node's log for the node of place `me`.
    pub fn line(&self, me: usize) -> String {
        format!(
            "node {me}: status mem_mb={} sent={} resent={} drafts={} taken={}",
            self.memory_mb, self.sent, self.resent, self.drafts, self.taken
        )
    }

    /// The numbers of a status line, or nothing where the line is another or lacks one of them.
    pub fn parse(line: &str) -> Option<Self> {
        let (_, numbers) = line.split_once(": status ")?;
        let mut stats = NodeStats::default();
        let mut found = 0_u8;
        for word in numbers.split_whitespace() {
            let (name, value) = word.split_once('=')?;
            let value: u64 = value.parse().ok()?;
            match name {
                "mem_mb" => stats.memory_mb = u32::try_from(value).ok()?,
                "sent" => stats.sent = value,
                "resent" => stats.resent = value,
                "drafts" => stats.drafts = value,
                "taken" => stats.taken = value,
                _ => continue,
            }
            found |= 1
                << ["mem_mb", "sent", "resent", "drafts", "taken"]
                    .iter()
                    .position(|n| *n == name)?;
        }
        (found == 0b1_1111).then_some(stats)
    }
}

/// Messages a second, sent by a node's links, from which on the PC is taken to be at work for a request. An idle ring's links send about one a second to each of the other nodes (measured on two and four PCs, loopback: 1 and 3
/// a second, so about 15 for sixteen, which is NOT measured); a ring that is asked sends thousands (4300 in under 5 s for 16 tokens on two PCs).
pub const BUSY_RATE: f64 = 40.0;
/// How long after the last sign of work a PC is still taken to be at work.
pub const QUIET_FOR: Duration = Duration::from_secs(30);

/// What the supervisor sees of a PC's node, for `Activity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Node {
    /// No node runs here.
    Absent,
    /// The node reads its share or waits for the others (no ring yet).
    Starting,
    /// The ring is complete; the node's latest status (none yet).
    Ready(Option<NodeStats>),
}

/// Whether a PC is at work for a request, from the messages its node's links send (the status line every `EVERY`). Used to keep a reading of the disk to the moments nothing is asked of the ring.
#[derive(Debug, Default)]
pub struct Activity {
    /// The count of messages last seen, and when it was seen to be that.
    seen: Option<(u64, Instant)>,
    /// When the PC was last taken to be at work.
    busy_at: Option<Instant>,
}

impl Activity {
    pub fn new() -> Self {
        Activity::default()
    }

    /// Told what the node is at `now` (often, a few times a second at most is enough): whether the PC is at work now or was within `QUIET_FOR`. A node that is starting or has not said its status is at work; so is one whose
    /// count has just come up by `BUSY_RATE` or more a second, or that began again from a lower count.
    pub fn at_work(&mut self, node: Node, now: Instant) -> bool {
        match node {
            Node::Absent => self.seen = None,
            Node::Starting | Node::Ready(None) => {
                self.seen = None;
                self.busy_at = Some(now);
            }
            Node::Ready(Some(s)) => match self.seen {
                Some((sent, _)) if s.sent == sent => {}
                Some((sent, at)) if s.sent > sent => {
                    let seconds = now.saturating_duration_since(at).as_secs_f64().max(0.001);
                    if (s.sent - sent) as f64 / seconds >= BUSY_RATE {
                        self.busy_at = Some(now);
                    }
                    self.seen = Some((s.sent, now));
                }
                // the first sight of a node, or a count lower than before (another node)
                _ => {
                    self.seen = Some((s.sent, now));
                    self.busy_at = Some(now);
                }
            },
        }
        self.busy_at
            .is_some_and(|at| now.saturating_duration_since(at) < QUIET_FOR)
    }
}

/// When the next status is due.
pub struct Pace {
    last: Option<Instant>,
    every: Duration,
}

impl Pace {
    pub fn new(every: Duration) -> Self {
        Pace { last: None, every }
    }

    /// Whether a status is due now (the first call is the first one due): it then counts as said.
    pub fn due(&mut self) -> bool {
        let due = self.last.is_none_or(|last| last.elapsed() >= self.every);
        if due {
            self.last = Some(Instant::now());
        }
        due
    }
}

/// The memory of this program that is in the RAM now, in bytes; nothing where the system does not say.
pub fn resident_bytes() -> Option<u64> {
    os::resident_bytes()
}

#[cfg(windows)]
mod os {
    use std::ffi::c_void;

    /// `PROCESS_MEMORY_COUNTERS` of psapi.
    #[repr(C)]
    struct Counters {
        size: u32,
        page_faults: u32,
        peak_working_set: usize,
        working_set: usize,
        quota_peak_paged_pool: usize,
        quota_paged_pool: usize,
        quota_peak_non_paged_pool: usize,
        quota_non_paged_pool: usize,
        pagefile: usize,
        peak_pagefile: usize,
    }

    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut Counters, size: u32)
        -> i32;
    }

    pub fn resident_bytes() -> Option<u64> {
        let mut counters = Counters {
            size: size_of::<Counters>() as u32,
            page_faults: 0,
            peak_working_set: 0,
            working_set: 0,
            quota_peak_paged_pool: 0,
            quota_paged_pool: 0,
            quota_peak_non_paged_pool: 0,
            quota_non_paged_pool: 0,
            pagefile: 0,
            peak_pagefile: 0,
        };
        // SAFETY: the pseudo handle of this process needs no closing; `counters` is the structure the call fills, and `size` is its size.
        let ok =
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.size) };
        (ok != 0).then_some(counters.working_set as u64)
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
mod os {
    pub fn resident_bytes() -> Option<u64> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let kib: u64 = status
            .lines()
            .find(|l| l.starts_with("VmRSS:"))?
            .split_whitespace()
            .nth(1)?
            .parse()
            .ok()?;
        Some(kib * 1024)
    }
}

#[cfg(not(any(windows, all(unix, not(target_os = "macos")))))]
mod os {
    pub fn resident_bytes() -> Option<u64> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats() -> NodeStats {
        NodeStats {
            memory_mb: 1709,
            sent: 51_234,
            resent: 12,
            drafts: 980,
            taken: 700,
        }
    }

    #[test]
    fn a_status_line_is_read_back_whole() {
        let line = stats().line(2);
        assert_eq!(
            line,
            "node 2: status mem_mb=1709 sent=51234 resent=12 drafts=980 taken=700"
        );
        assert_eq!(NodeStats::parse(&line), Some(stats()));
        // a program that wrote it with a prefix of its own (a log with times) is read the same, and a number more is left out
        assert_eq!(
            NodeStats::parse(&format!("[12:00:01] {line} future=9")),
            Some(stats())
        );
    }

    #[test]
    fn a_line_that_is_not_a_whole_status_says_nothing() {
        for line in [
            "",
            "node 0: share ready in 27 s: 1709 MB of layers",
            "node 2: status mem_mb=1709 sent=51234 resent=12 drafts=980",
            "node 2: status mem_mb=1709 sent=51234 resent=12 drafts=980 taken=x",
            "node 2: status mem_mb=1709 mem_mb=1709 sent=1 resent=1 drafts=1",
            "node 2: status mem_mb=99999999999 sent=1 resent=1 drafts=1 taken=1",
            "node 2: status mem_mb=1709 sent=-1 resent=12 drafts=980 taken=700",
        ] {
            assert_eq!(NodeStats::parse(line), None, "{line}");
        }
    }

    #[test]
    fn the_numbers_come_from_what_the_node_counts() {
        let links = LinkStats {
            sent: 10,
            delivered: 9,
            retransmitted: 2,
            duplicates: 1,
            ahead: 0,
            rejected: 0,
            acks_alone: 4,
        };
        assert_eq!(
            NodeStats::of(links, (7, 5), Some(3_500_000_000)),
            NodeStats {
                memory_mb: 3500,
                sent: 10,
                resent: 2,
                drafts: 7,
                taken: 5
            }
        );
        assert_eq!(NodeStats::of(links, (0, 0), None).memory_mb, 0);
        assert_eq!(
            NodeStats::of(links, (0, 0), Some(u64::MAX)).memory_mb,
            u32::MAX
        );
    }

    #[test]
    fn a_status_is_due_at_first_and_then_every_so_long() {
        let mut pace = Pace::new(Duration::from_millis(60));
        assert!(pace.due());
        assert!(!pace.due());
        std::thread::sleep(Duration::from_millis(80));
        assert!(pace.due());
    }

    /// What making a status line costs the thread of the ring (a line every `EVERY`): run with `cargo test --release -p mesh-peer --lib what_a_status_costs -- --ignored --nocapture`. Only the calls' own time, not the effect on a ring's speed.
    #[test]
    #[ignore = "a measurement"]
    fn what_a_status_costs() {
        let links = LinkStats {
            sent: 51_234,
            delivered: 51_000,
            retransmitted: 12,
            duplicates: 1,
            ahead: 0,
            rejected: 0,
            acks_alone: 400,
        };
        let runs = 20_000_u32;
        let (mut memory, mut line) = (Duration::ZERO, Duration::ZERO);
        let mut bytes = 0;
        for _ in 0..runs {
            let began = Instant::now();
            let held = resident_bytes();
            memory += began.elapsed();
            let began = Instant::now();
            bytes += NodeStats::of(links, (980, 700), held).line(3).len();
            line += began.elapsed();
        }
        println!(
            "status: memory of the process {:.2} us a call, the line {:.2} us a call ({} bytes), {runs} calls each",
            memory.as_secs_f64() * 1e6 / f64::from(runs),
            line.as_secs_f64() * 1e6 / f64::from(runs),
            bytes / runs as usize
        );
    }

    fn said(sent: u64) -> Node {
        Node::Ready(Some(NodeStats {
            memory_mb: 1709,
            sent,
            resent: 0,
            drafts: 0,
            taken: 0,
        }))
    }

    #[test]
    fn a_ring_nobody_asks_is_quiet_once_it_has_been_so_a_while() {
        let (base, mut work) = (Instant::now(), Activity::new());
        let at = |s: u64| base + Duration::from_secs(s);
        // no node: quiet at once; a node reading its share, or waiting for the ring, or not yet saying its status: at work
        assert!(!work.at_work(Node::Absent, at(0)));
        assert!(work.at_work(Node::Starting, at(1)));
        assert!(work.at_work(Node::Ready(None), at(2)));
        // the first status seen counts as work; then 5 messages in 5 s (a ring of two PCs idle: one a second) are not
        assert!(work.at_work(said(7374), at(3)));
        let mut sent = 7374;
        for second in (8..=60).step_by(5) {
            sent += 5;
            let busy = work.at_work(said(sent), at(second));
            assert_eq!(busy, second < 3 + 30, "at {second} s");
        }
        // the status that comes again with the same count says nothing new
        assert!(!work.at_work(said(sent), at(62)));
    }

    #[test]
    fn a_request_is_seen_in_the_count_and_forgotten_after_a_while() {
        let (base, mut work) = (Instant::now(), Activity::new());
        let at = |s: u64| base + Duration::from_secs(s);
        assert!(work.at_work(said(1000), at(0)));
        assert!(!work.at_work(said(1005), at(40)));
        // 4300 messages in 5 s: the ring is asked (what a request of 16 tokens made on two PCs)
        assert!(work.at_work(said(5305), at(45)));
        assert!(work.at_work(said(5310), at(50)));
        assert!(work.at_work(said(5315), at(74)));
        assert!(!work.at_work(said(5320), at(76)));
        // a count lower than the last: another node began, not a quiet one
        assert!(work.at_work(said(40), at(80)));
        // a ring of sixteen idle (15 a second, as extrapolated) is still quiet
        assert!(!work.at_work(said(40 + 75), at(115)));
        assert!(!work.at_work(said(40 + 150), at(120)));
    }

    #[test]
    fn a_node_that_ends_leaves_the_pc_quiet_after_the_wait() {
        let (base, mut work) = (Instant::now(), Activity::new());
        let at = |s: u64| base + Duration::from_secs(s);
        assert!(work.at_work(said(1), at(0)));
        assert!(work.at_work(said(100_000), at(5)));
        assert!(work.at_work(Node::Absent, at(10)));
        assert!(!work.at_work(Node::Absent, at(36)));
        // and a node that begins again is at work and its count is read from nothing
        assert!(work.at_work(Node::Starting, at(40)));
        assert!(work.at_work(said(3), at(41)));
    }

    #[test]
    fn this_program_knows_its_memory() {
        let held = vec![1_u8; 64 << 20];
        let bytes = resident_bytes().expect("Windows and Linux say it");
        assert!(bytes >= held.len() as u64, "{bytes}");
        assert!(bytes < 1 << 40);
        drop(held);
    }
}
