//! Single-owner, token-round-robin admission. Weights are borrowed once.
//! No background worker, blocking waiter, deadline or kernel preemption.
use crate::{DecoderStack, DecoderStackSession, Result};
use mesh_engine::Tensor;
use std::{collections::VecDeque, error::Error, fmt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Pool-local handle, not a global identity or authorization token.
pub struct SessionId(u64);
impl SessionId {
    pub fn get(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolError {
    InvalidLimits,
    Full,
    Missing,
    NotTurn,
    OneTokenRequired,
    Overflow,
    CacheBudget { required: usize, budget: usize },
}
impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "session pool: {self:?}")
    }
}
impl Error for PoolError {}

struct Entry<'a> {
    id: SessionId,
    session: DecoderStackSession<'a>,
}
pub struct SessionPool<'a> {
    stack: &'a DecoderStack,
    entries: VecDeque<Entry<'a>>,
    ready: VecDeque<SessionId>,
    max_sessions: usize,
    cache_budget: usize,
    cache_bytes: usize,
    next_id: u64,
}
impl<'a> SessionPool<'a> {
    /// Persistent K/V payload only; dense/provider weights, workspace, inputs,
    /// outputs, allocator and queue metadata are outside this budget.
    pub fn new(stack: &'a DecoderStack, max_sessions: usize, cache_budget: usize) -> Result<Self> {
        if !(1..=64).contains(&max_sessions) || cache_budget == 0 {
            return Err(PoolError::InvalidLimits.into());
        }
        let mut entries = VecDeque::new();
        entries.try_reserve_exact(max_sessions)?;
        let mut ready = VecDeque::new();
        ready.try_reserve_exact(max_sessions)?;
        Ok(Self {
            stack,
            entries,
            ready,
            max_sessions,
            cache_budget,
            cache_bytes: 0,
            next_id: 1,
        })
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn cache_payload_bytes(&self) -> usize {
        self.cache_bytes
    }
    pub fn ready_order(&self) -> impl Iterator<Item = SessionId> + '_ {
        self.ready.iter().copied()
    }
    /// Reject before session allocation. New participants join the tail; IDs
    /// never reuse a cancelled/completed slot. No hidden pending-admission queue.
    pub fn admit(&mut self, capacity: usize) -> Result<SessionId> {
        let id = self.admit_paused(capacity)?;
        self.ready.push_back(id);
        Ok(id)
    }
    /// Retain an admitted context without blocking ready work until resumed.
    pub fn admit_paused(&mut self, capacity: usize) -> Result<SessionId> {
        if self.entries.len() == self.max_sessions {
            return Err(PoolError::Full.into());
        }
        let bytes = self.stack.cache_payload_bytes(capacity)?;
        let required = self
            .cache_bytes
            .checked_add(bytes)
            .ok_or(PoolError::Overflow)?;
        if required > self.cache_budget {
            return Err(PoolError::CacheBudget {
                required,
                budget: self.cache_budget,
            }
            .into());
        }
        let next = self.next_id.checked_add(1).ok_or(PoolError::Overflow)?;
        let session = self.stack.session(capacity, bytes)?;
        let id = SessionId(self.next_id);
        self.entries.push_back(Entry { id, session });
        self.cache_bytes = required;
        self.next_id = next;
        Ok(id)
    }
    /// Idempotent transitions. A resumed session joins the ready tail.
    pub fn resume(&mut self, id: SessionId) -> Result<()> {
        self.position(id)?;
        if !self.ready.contains(&id) {
            self.ready.push_back(id);
        }
        Ok(())
    }
    pub fn pause(&mut self, id: SessionId) -> Result<()> {
        self.position(id)?;
        self.ready.retain(|entry| *entry != id);
        Ok(())
    }
    pub fn position(&self, id: SessionId) -> Result<usize> {
        Ok(self
            .entries
            .iter()
            .find(|e| e.id == id)
            .ok_or(PoolError::Missing)?
            .session
            .len())
    }
    pub fn layer_positions(&self, id: SessionId) -> Result<Vec<usize>> {
        Ok(self
            .entries
            .iter()
            .find(|e| e.id == id)
            .ok_or(PoolError::Missing)?
            .session
            .layer_positions()
            .collect())
    }
    pub fn workspace_bytes(&self, id: SessionId) -> Result<usize> {
        self.entries
            .iter()
            .find(|e| e.id == id)
            .ok_or(PoolError::Missing)?
            .session
            .workspace_bytes(1)
    }
    /// Explicit completion/cancellation; removes K/V and releases its payload
    /// reservation. Does not cancel an executing synchronous callback.
    pub fn remove(&mut self, id: SessionId) -> Result<()> {
        let index = self
            .entries
            .iter()
            .position(|e| e.id == id)
            .ok_or(PoolError::Missing)?;
        let entry = self.entries.remove(index).ok_or(PoolError::Missing)?;
        self.cache_bytes -= entry.session.cache_payload_bytes();
        self.ready.retain(|entry| *entry != id);
        Ok(())
    }
    /// Grouped-provider equivalent of append_with, with identical ready/error turns.
    pub fn append_grouped_with<T>(
        &mut self,
        id: SessionId,
        input: &Tensor,
        budget: usize,
        execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        finish: impl FnOnce(Tensor) -> Result<T>,
    ) -> Result<T> {
        if input.rows() != 1 {
            return Err(PoolError::OneTokenRequired.into());
        }
        if !self.entries.iter().any(|e| e.id == id) {
            return Err(PoolError::Missing.into());
        }
        if self.ready.front() != Some(&id) {
            return Err(PoolError::NotTurn.into());
        }
        let result = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(PoolError::Missing)?
            .session
            .append_grouped_with(input, budget, execute, finish);
        self.ready.rotate_left(1);
        result
    }
    /// One ready session gets one token attempt, then moves to the tail, including
    /// returned errors (no implicit retry). Invalid IDs/turns/chunk shapes consume
    /// no turn. Session K/V commits only after `finish` succeeds. A callback panic
    /// or nonreturning kernel is outside this returned-error fairness contract.
    pub fn append_with<T>(
        &mut self,
        id: SessionId,
        input: &Tensor,
        budget: usize,
        execute: impl FnMut(usize, usize, &[f32]) -> Result<Vec<f32>>,
        finish: impl FnOnce(Tensor) -> Result<T>,
    ) -> Result<T> {
        if input.rows() != 1 {
            return Err(PoolError::OneTokenRequired.into());
        }
        if !self.entries.iter().any(|e| e.id == id) {
            return Err(PoolError::Missing.into());
        }
        if self.ready.front() != Some(&id) {
            return Err(PoolError::NotTurn.into());
        }
        let result = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(PoolError::Missing)?
            .session
            .append_with(input, budget, execute, finish);
        self.ready.rotate_left(1);
        result
    }
}

#[cfg(test)]
mod tests;
