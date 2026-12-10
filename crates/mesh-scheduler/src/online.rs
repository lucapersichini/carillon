//! Bounded process-local observations and deterministic switching hysteresis.
//! A local wall-time measurement is not proof of useful remote contribution.
use crate::{ExpertCost, Plan, Queues, ScheduleError, evaluate, plan};
use std::{
    error::Error,
    fmt,
    time::{Duration, Instant},
};
pub const MAX_OBSERVATIONS: usize = 128;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lane {
    Local,
    Remote,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CostKey {
    pub context: [u8; 32],
    pub expert: u32,
    pub lane: Lane,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObservationError {
    InvalidTtl,
    InvalidSample,
    Future,
    Expired,
    OutOfOrder,
}
impl fmt::Display for ObservationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cost observation: {self:?}")
    }
}
impl Error for ObservationError {}
#[derive(Debug, Clone, Copy)]
pub struct Estimate {
    pub mean: Duration,
    pub deviation: Duration,
    pub cost: Duration,
    pub samples: u64,
    pub age: Duration,
}
struct Entry {
    key: CostKey,
    mean_ns: u64,
    deviation_ns: u64,
    samples: u64,
    at: Instant,
}
pub struct Observations {
    ttl: Duration,
    entries: Vec<Entry>,
}
impl Observations {
    pub fn new(ttl: Duration) -> Result<Self, ObservationError> {
        if ttl.is_zero() || ttl > Duration::from_secs(300) {
            return Err(ObservationError::InvalidTtl);
        }
        Ok(Self {
            ttl,
            entries: Vec::new(),
        })
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    /// Only accepted successful operations belong here. Completed-at and ingest
    /// time are separate, so a slow sibling lane cannot refresh an old sample.
    pub fn observe(
        &mut self,
        key: CostKey,
        sample: Duration,
        at: Instant,
        now: Instant,
    ) -> Result<(), ObservationError> {
        if sample > Duration::from_secs(60) {
            return Err(ObservationError::InvalidSample);
        }
        if at > now {
            return Err(ObservationError::Future);
        }
        let age = now
            .checked_duration_since(at)
            .ok_or(ObservationError::Future)?;
        if age >= self.ttl {
            return Err(ObservationError::Expired);
        }
        if let Some(entry) = self.entries.iter().find(|entry| entry.key == key)
            && at <= entry.at
        {
            return Err(ObservationError::OutOfOrder);
        }
        self.entries.retain(|entry| {
            now.checked_duration_since(entry.at)
                .is_none_or(|age| age < self.ttl)
        });
        let ns = sample.as_nanos() as u64; // <=60s, checked above.
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.key == key) {
            let delta = entry.mean_ns.abs_diff(ns);
            entry.mean_ns = (3 * entry.mean_ns + ns).div_ceil(4);
            entry.deviation_ns = (3 * entry.deviation_ns + delta).div_ceil(4);
            entry.samples = entry.samples.saturating_add(1);
            entry.at = at;
            return Ok(());
        }
        if self.entries.len() == MAX_OBSERVATIONS {
            let index = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(index, entry)| (entry.at, *index))
                .unwrap()
                .0;
            self.entries.remove(index);
        }
        self.entries.push(Entry {
            key,
            mean_ns: ns,
            deviation_ns: 0,
            samples: 1,
            at,
        });
        Ok(())
    }
    pub fn estimate(&self, key: CostKey, now: Instant) -> Option<Estimate> {
        let entry = self.entries.iter().find(|entry| entry.key == key)?;
        if now < entry.at {
            return None;
        }
        let age = now.checked_duration_since(entry.at)?;
        if age >= self.ttl {
            return None;
        }
        Some(Estimate {
            mean: Duration::from_nanos(entry.mean_ns),
            deviation: Duration::from_nanos(entry.deviation_ns),
            cost: Duration::from_nanos(entry.mean_ns + entry.deviation_ns),
            samples: entry.samples,
            age,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SwitchMargin {
    pub absolute: Duration,
    pub relative_bps: u16,
}
impl Default for SwitchMargin {
    fn default() -> Self {
        Self {
            absolute: Duration::from_micros(50),
            relative_bps: 500,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionReason {
    Initial,
    Unchanged,
    HeldByMargin,
    Switched,
    Forced,
}
pub struct Decision {
    pub plan: Plan,
    pub reason: DecisionReason,
    pub required_gain: Duration,
}
#[derive(Clone)]
struct Previous {
    context: [u8; 32],
    experts: Vec<u32>,
    remote: Vec<bool>,
}
#[derive(Clone)]
pub struct StablePlanner {
    margin: SwitchMargin,
    previous: Option<Previous>,
}
impl StablePlanner {
    pub fn new(margin: SwitchMargin) -> Result<Self, ScheduleError> {
        if margin.relative_bps > 10_000 {
            return Err(ScheduleError::InvalidTasks);
        }
        Ok(Self {
            margin,
            previous: None,
        })
    }
    pub fn reset(&mut self) {
        self.previous = None;
    }
    pub fn choose(
        &mut self,
        context: [u8; 32],
        tasks: &[ExpertCost],
        queues: Queues,
    ) -> Result<Decision, ScheduleError> {
        let best = plan(tasks, queues)?;
        let experts: Vec<_> = tasks.iter().map(|task| task.expert).collect();
        let mut decision = Decision {
            plan: best,
            reason: DecisionReason::Initial,
            required_gain: Duration::ZERO,
        };
        if let Some(previous) = self
            .previous
            .as_ref()
            .filter(|p| p.context == context && p.experts == experts)
        {
            match evaluate(tasks, queues, &previous.remote) {
                Ok(old) => {
                    let relative = old
                        .critical_path
                        .as_nanos()
                        .checked_mul(self.margin.relative_bps as u128)
                        .ok_or(ScheduleError::Overflow)?
                        .div_ceil(10_000);
                    let seconds = relative / 1_000_000_000;
                    let nanos = (relative % 1_000_000_000) as u32;
                    let relative = Duration::new(
                        u64::try_from(seconds).map_err(|_| ScheduleError::Overflow)?,
                        nanos,
                    );
                    decision.required_gain = self.margin.absolute.max(relative);
                    if old.remote() == decision.plan.remote() {
                        decision.reason = DecisionReason::Unchanged;
                    } else if old
                        .critical_path
                        .saturating_sub(decision.plan.critical_path)
                        <= decision.required_gain
                    {
                        decision.plan = old;
                        decision.reason = DecisionReason::HeldByMargin;
                    } else {
                        decision.reason = DecisionReason::Switched;
                    }
                }
                Err(_) => decision.reason = DecisionReason::Forced,
            }
        }
        self.previous = Some(Previous {
            context,
            experts,
            remote: decision.plan.remote().to_vec(),
        });
        Ok(decision)
    }
}

#[cfg(test)]
mod tests;
