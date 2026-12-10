//! Caller-driven refresh admission, not a background execution service.
use std::time::{Duration, Instant};
pub const MAX_CANDIDATES: usize = 32;
#[derive(Clone, Copy)]
pub struct Config {
    pub window: Duration,
    pub max_attempts: usize,
    pub wall_budget: Duration,
    pub min_age: Duration,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            window: Duration::from_secs(30),
            max_attempts: 4,
            wall_budget: Duration::from_millis(500),
            min_age: Duration::from_secs(5),
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Candidate {
    pub expert: u32,
    pub remote: bool,
    /// None means missing or expired; only fresh observation ages belong here.
    pub age: Option<Duration>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyError {
    InvalidConfig,
    InvalidCandidates,
    WrongContext,
    Clock,
    InFlight,
    NoAttempt,
}
impl std::fmt::Display for PolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "refresh policy: {self:?}")
    }
}
impl std::error::Error for PolicyError {}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Skip {
    NoDueCandidate,
    AttemptsExhausted,
    WallBudgetExhausted,
}
#[derive(Debug)]
pub struct Grant {
    pub candidate: Candidate,
    pub timeout: Duration,
}
#[derive(Debug)]
pub enum Admission {
    Ready(Grant),
    Skipped(Skip),
}
#[derive(Debug, Clone, Copy)]
pub struct Usage {
    pub attempts: usize,
    pub wall_time: Duration,
    pub remaining: Duration,
}
pub struct Policy {
    context: [u8; 32],
    config: Config,
    window_at: Instant,
    last_at: Instant,
    attempted: Vec<(u32, bool)>,
    wall: Duration,
    active: Option<Instant>,
}
impl Policy {
    pub fn new(context: [u8; 32], config: Config, now: Instant) -> Result<Self, PolicyError> {
        if config.window < Duration::from_secs(1)
            || config.window > Duration::from_secs(300)
            || config.max_attempts == 0
            || config.max_attempts > MAX_CANDIDATES
            || config.wall_budget.is_zero()
            || config.wall_budget > config.window
            || config.min_age > Duration::from_secs(300)
        {
            return Err(PolicyError::InvalidConfig);
        }
        Ok(Self {
            context,
            config,
            window_at: now,
            last_at: now,
            attempted: Vec::new(),
            wall: Duration::ZERO,
            active: None,
        })
    }
    pub fn context(&self) -> [u8; 32] {
        self.context
    }
    pub fn usage(&self) -> Usage {
        Usage {
            attempts: self.attempted.len(),
            wall_time: self.wall,
            remaining: self.config.wall_budget.saturating_sub(self.wall),
        }
    }
    /// Validate before mutation. At most one admitted operation can be pending.
    /// Missing/expired first, then oldest age, then expert ID and local before
    /// remote. Each target gets at most one attempt per fixed window, including
    /// failures. Explicit caller invocation is the only source of work.
    pub fn admit(
        &mut self,
        context: [u8; 32],
        candidates: &[Candidate],
        now: Instant,
    ) -> Result<Admission, PolicyError> {
        if context != self.context {
            return Err(PolicyError::WrongContext);
        }
        if now < self.last_at {
            return Err(PolicyError::Clock);
        }
        if self.active.is_some() {
            return Err(PolicyError::InFlight);
        }
        if candidates.len() > MAX_CANDIDATES
            || candidates.iter().enumerate().any(|(i, c)| {
                c.age.is_some_and(|age| age > Duration::from_secs(300))
                    || candidates[..i]
                        .iter()
                        .any(|other| other.expert == c.expert && other.remote == c.remote)
            })
        {
            return Err(PolicyError::InvalidCandidates);
        }
        self.last_at = now;
        if now.duration_since(self.window_at) >= self.config.window {
            self.window_at = now;
            self.attempted.clear();
            self.wall = Duration::ZERO;
        }
        if self.attempted.len() >= self.config.max_attempts {
            return Ok(Admission::Skipped(Skip::AttemptsExhausted));
        }
        let remaining = self.config.wall_budget.saturating_sub(self.wall);
        if remaining.is_zero() {
            return Ok(Admission::Skipped(Skip::WallBudgetExhausted));
        }
        let candidate = candidates
            .iter()
            .filter(|candidate| {
                candidate.age.is_none_or(|age| age >= self.config.min_age)
                    && !self
                        .attempted
                        .contains(&(candidate.expert, candidate.remote))
            })
            .min_by_key(|candidate| {
                (
                    candidate.age.is_some(),
                    std::cmp::Reverse(candidate.age.unwrap_or_default()),
                    candidate.expert,
                    candidate.remote,
                )
            });
        let Some(candidate) = candidate else {
            return Ok(Admission::Skipped(Skip::NoDueCandidate));
        };
        self.attempted.push((candidate.expert, candidate.remote));
        self.active = Some(now);
        Ok(Admission::Ready(Grant {
            candidate: *candidate,
            timeout: remaining.min(Duration::from_secs(60)),
        }))
    }
    /// Charge actual wall time on both success and failure. Overruns remain
    /// visible and exhaust admission; this cannot preempt synchronous kernels.
    pub fn finish(&mut self, now: Instant) -> Result<(), PolicyError> {
        let started = self.active.ok_or(PolicyError::NoAttempt)?;
        if now < self.last_at {
            return Err(PolicyError::Clock);
        }
        self.wall = self.wall.saturating_add(now.duration_since(started));
        self.last_at = now;
        self.active = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
