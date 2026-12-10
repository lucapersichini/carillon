//! Reading the weights of the next layer into the cores' caches while a node waits for the exchange of the layer before (ADR 0101, PERF-196, PERF-197): the BASE of the ring, on whatever the ring's nodes run.
//!
//! The owner is memory-bound and the exchange waits with the memory idle. The weights of the next layer that are known before its input is (the Mamba-2 and attention projections, the shared expert) are read ahead:
//! the parts that the pool workers will compute are read by those workers, which stop the moment the exchange is over (`ReadAheadGate::cancel`: no wait is too short for it), and the part of the calling thread, which
//! is busy exchanging, is read a few cache lines at a time between two polls of the socket (`ReadAheadCursor::step`, called from the link's idle hook). Reads only: no bit of any result changes.
use std::sync::Arc;

/// Lets a node cut short the reads-ahead it has handed out (`HybridNode::read_ahead`): each notices within a microsecond once `cancel` has been called.
#[derive(Clone, Default)]
pub struct ReadAheadGate(Arc<std::sync::atomic::AtomicU64>);

impl ReadAheadGate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Stops the reads-ahead handed out so far.
    pub fn cancel(&self) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    /// A check that is true until the next `cancel`.
    pub(crate) fn live_token(&self) -> Arc<dyn Fn() -> bool + Send + Sync> {
        let counter = self.0.clone();
        let stamp = counter.load(std::sync::atomic::Ordering::Acquire);
        Arc::new(move || counter.load(std::sync::atomic::Ordering::Relaxed) == stamp)
    }
}

/// The part of a read-ahead the calling thread does itself, a few cache lines at a time between two polls of the exchange (see `HybridNode::read_ahead`).
pub struct ReadAheadCursor {
    ranges: Vec<(Arc<[u16]>, std::ops::Range<usize>)>,
    /// f32 matrices read after the `ranges` (the experts' router, PERF-230): each a matrix and the range of its values this thread reads.
    floats: Vec<(Arc<[f32]>, std::ops::Range<usize>)>,
    at: usize,
    pos: usize,
    live: Arc<dyn Fn() -> bool + Send + Sync>,
}

impl ReadAheadCursor {
    /// A cursor over `ranges` (each a weight matrix and the range of its elements this thread reads), that stops when `live` says the read-ahead is over.
    pub(crate) fn new(
        ranges: Vec<(Arc<[u16]>, std::ops::Range<usize>)>,
        live: Arc<dyn Fn() -> bool + Send + Sync>,
    ) -> Self {
        Self {
            ranges,
            floats: Vec::new(),
            at: 0,
            pos: 0,
            live,
        }
    }

    /// The same cursor that, once its u16 ranges are read, reads `floats` too (each an f32 matrix and the range of its values).
    pub(crate) fn with_floats(mut self, floats: Vec<(Arc<[f32]>, std::ops::Range<usize>)>) -> Self {
        self.floats = floats;
        self
    }

    /// Reads up to `lines` cache lines (64 bytes each) ahead and returns whether nothing is left (or the read-ahead was cancelled).
    pub fn step(&mut self, lines: usize) -> bool {
        if !(self.live)() {
            return true;
        }
        let (mut left, mut sink) = (lines, 0_u64);
        let total = self.ranges.len() + self.floats.len();
        while left > 0 && self.at < total {
            // the u16 ranges first (32 elements a line), then the f32 ones (16 a line)
            let (from, end, range_end, per_line) = if self.at < self.ranges.len() {
                let (weights, range) = &self.ranges[self.at];
                let from = range.start + self.pos;
                let end = (from + left * 32).min(range.end);
                for line in weights[from..end].chunks(32) {
                    sink = sink.wrapping_add(u64::from(line[0]));
                }
                (from, end, range.end, 32)
            } else {
                let (values, range) = &self.floats[self.at - self.ranges.len()];
                let from = range.start + self.pos;
                let end = (from + left * 16).min(range.end);
                for line in values[from..end].chunks(16) {
                    sink = sink.wrapping_add(u64::from(line[0].to_bits()));
                }
                (from, end, range.end, 16)
            };
            left -= (end - from).div_ceil(per_line).min(left);
            let start = from - self.pos;
            self.pos = end - start;
            if end >= range_end {
                self.at += 1;
                self.pos = 0;
            }
        }
        std::hint::black_box(sink);
        self.at >= total
    }

    /// Cache lines still to read.
    pub fn lines_left(&self) -> usize {
        let u16s = self.ranges[self.at.min(self.ranges.len())..]
            .iter()
            .enumerate()
            .map(|(i, (_, r))| {
                let from = if i == 0 { r.start + self.pos } else { r.start };
                (r.end - from).div_ceil(32)
            })
            .sum::<usize>();
        let skipped = self.at.saturating_sub(self.ranges.len());
        let f32s = self.floats[skipped.min(self.floats.len())..]
            .iter()
            .enumerate()
            .map(|(i, (_, r))| {
                let from = if i == 0 && self.at >= self.ranges.len() {
                    r.start + self.pos
                } else {
                    r.start
                };
                (r.end - from).div_ceil(16)
            })
            .sum::<usize>();
        u16s + f32s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cursor(gate: &ReadAheadGate) -> ReadAheadCursor {
        let a: Arc<[u16]> = vec![1_u16; 32 * 10].into(); // 10 cache lines
        let b: Arc<[u16]> = vec![2_u16; 32 * 5 + 7].into(); // 5 lines and a partial one
        ReadAheadCursor {
            ranges: vec![(a, 0..320), (b, 0..167)],
            floats: Vec::new(),
            at: 0,
            pos: 0,
            live: gate.live_token(),
        }
    }

    /// The f32 ranges (the router) are read after the u16 ones, 16 values a cache line, every line once, across the boundary between the two kinds.
    #[test]
    fn the_cursor_reads_f32_ranges_after_the_u16_ones_a_line_at_a_time() {
        let gate = ReadAheadGate::new();
        let router: Arc<[f32]> = vec![1_f32; 16 * 10 + 5].into(); // 10 lines and a partial one
        let mut c = cursor(&gate).with_floats(vec![(router.clone(), 0..165), (router, 16..80)]);
        assert_eq!(c.lines_left(), 16 + 11 + 4);
        assert!(!c.step(16)); // all the u16 lines
        assert_eq!(c.lines_left(), 15);
        assert!(!c.step(5)); // five lines of the first matrix
        assert_eq!(c.lines_left(), 10);
        assert!(!c.step(6)); // the rest of the first matrix (its last line holds five values)
        assert_eq!(c.lines_left(), 4);
        assert!(!c.step(1)); // a line of the second range
        assert_eq!(c.lines_left(), 3);
        assert!(c.step(100));
        assert_eq!(c.lines_left(), 0);
        assert!(c.step(1), "a finished cursor stays finished");
    }

    /// The cursor reads every cache line of its ranges once, a few at a time across the end of one range into the next, and says when it is done; a cancelled gate stops it where it is.
    #[test]
    fn the_cursor_reads_every_line_once_and_a_cancelled_gate_stops_it() {
        let gate = ReadAheadGate::new();
        let mut c = cursor(&gate);
        assert_eq!(c.lines_left(), 16);
        assert!(!c.step(4));
        assert_eq!(c.lines_left(), 12);
        assert!(!c.step(8)); // the rest of the first range and two lines of the second
        assert_eq!(c.lines_left(), 4);
        assert!(c.step(100));
        assert_eq!(c.lines_left(), 0);
        assert!(c.step(1), "a finished cursor stays finished");
        let mut c = cursor(&gate);
        assert!(!c.step(3));
        gate.cancel();
        assert!(c.step(3), "cancelled");
        assert_eq!(c.lines_left(), 13, "nothing was read after the cancel");
        // a cursor made after the cancel is live again
        let mut fresh = cursor(&gate);
        assert!(!fresh.step(1));
    }
}
