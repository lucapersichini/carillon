//! Attention by heads, served by an owner besides its experts (ADR 0100). The owner holds, for every layer of the model, the layer of the query heads it serves (an attention
//! shard of the engine) and, for each session that asks, the K/V cache of those heads. A request carries the layer-normalized input rows of one or more tokens and the length the
//! sender believes the cache has; the answer is the part of the layer's output that these heads give. The parts of all the owners, added up, are the output of the layer, so a
//! session peer that asks every owner never holds the attention matrices or the cache of the model itself.
use mesh_engine::{AttentionSession, CausalAttention, Tensor};
use std::collections::HashMap;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Workspace one request may use, and the cache budget of one layer of one session.
const WORKSPACE_BYTES: usize = 64 << 20;
const CACHE_BYTES: usize = 1 << 30;
/// Positions a layer of a new session starts with; the cache doubles as the session needs, up to the capacity, so that a session costs what it uses.
const INITIAL_POSITIONS: usize = 256;

/// Why a request was refused; each is a code of `Message::Failure`.
#[derive(Debug, PartialEq, Eq)]
pub enum AttendError {
    /// The layer is not one of the model's.
    Layer,
    /// The input is not whole rows of the hidden size, or has no rows.
    Width,
    /// The sender believes the cache holds more positions than it does: the two have lost step.
    Ahead,
    /// No room for another session, or for more positions in this one.
    Full,
    /// The engine refused (a non-finite value, a budget).
    Engine,
}
impl AttendError {
    pub fn code(&self) -> u32 {
        match self {
            Self::Layer => 4,
            Self::Width | Self::Engine => 1,
            Self::Ahead => 7,
            Self::Full => 8,
        }
    }
}

/// What serving attention has cost so far, around the computation alone (not the network).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttentionTotals {
    pub calls: u64,
    pub tokens: u64,
    pub nanos: u64,
    pub rollbacks: u64,
    pub sessions: u64,
}

struct Held {
    layers: Vec<Option<AttentionSession<'static>>>,
}

pub struct AttentionShards {
    layers: &'static [CausalAttention],
    hidden: usize,
    capacity: usize,
    max_sessions: usize,
    sessions: Mutex<HashMap<u64, Arc<Mutex<Held>>>>,
    calls: AtomicU64,
    tokens: AtomicU64,
    nanos: AtomicU64,
    rollbacks: AtomicU64,
    created: AtomicU64,
}

impl AttentionShards {
    /// The shard layer of every layer of the model, in order, each session holding at most `capacity` positions (its cache starts at 256 and doubles as it needs), and at most `max_sessions` sessions at once. The layers live
    /// for the rest of the process (an owner serves until it is stopped).
    pub fn new(
        layers: Vec<CausalAttention>,
        capacity: usize,
        max_sessions: usize,
    ) -> io::Result<Self> {
        let hidden = layers
            .first()
            .map(CausalAttention::hidden_size)
            .ok_or_else(|| invalid("no attention layers"))?;
        if layers.iter().any(|l| l.hidden_size() != hidden)
            || capacity == 0
            || max_sessions == 0
            || hidden * mesh_protocol::MAX_BATCH_TOKENS > mesh_protocol::MAX_ELEMENTS
        {
            return Err(invalid("invalid attention shards"));
        }
        // Every layer must be able to open a session of this capacity, so that a request fails at the start of the run and not in the middle of it.
        for layer in &layers {
            layer
                .session(capacity, CACHE_BYTES)
                .map_err(|e| invalid(&format!("{e:?}")))?;
        }
        Ok(Self {
            layers: Box::leak(layers.into_boxed_slice()),
            hidden,
            capacity,
            max_sessions,
            sessions: Mutex::new(HashMap::new()),
            calls: AtomicU64::new(0),
            tokens: AtomicU64::new(0),
            nanos: AtomicU64::new(0),
            rollbacks: AtomicU64::new(0),
            created: AtomicU64::new(0),
        })
    }
    pub fn layers(&self) -> usize {
        self.layers.len()
    }
    pub fn hidden(&self) -> usize {
        self.hidden
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn totals(&self) -> AttentionTotals {
        AttentionTotals {
            calls: self.calls.load(Ordering::Relaxed),
            tokens: self.tokens.load(Ordering::Relaxed),
            nanos: self.nanos.load(Ordering::Relaxed),
            rollbacks: self.rollbacks.load(Ordering::Relaxed),
            sessions: self.created.load(Ordering::Relaxed),
        }
    }
    /// Sessions held now.
    pub fn open_sessions(&self) -> usize {
        self.sessions.lock().map_or(0, |m| m.len())
    }
    /// The K/V payload held now by all the sessions, in bytes (float cells allocated, not allocator capacity or RSS): what the sessions cost in memory.
    pub fn held_bytes(&self) -> usize {
        let Ok(sessions) = self.sessions.lock() else {
            return 0;
        };
        sessions
            .values()
            .filter_map(|held| held.lock().ok())
            .map(|held| {
                held.layers
                    .iter()
                    .flatten()
                    .map(AttentionSession::payload_bytes)
                    .sum::<usize>()
            })
            .sum()
    }
    /// The part of layer `layer`'s output that these heads give for `tokens` rows of `input` (the rows laid out one after the other), on session `session` whose cache is taken back
    /// to `start` positions first. `start` beyond the cache is refused; `start == 0` begins the session again.
    pub fn attend(
        &self,
        session: u64,
        layer: usize,
        start: usize,
        tokens: usize,
        input: &[f32],
    ) -> Result<Vec<f32>, AttendError> {
        if layer >= self.layers.len() {
            return Err(AttendError::Layer);
        }
        if tokens == 0
            || tokens > mesh_protocol::MAX_BATCH_TOKENS
            || input.len() != tokens * self.hidden
        {
            return Err(AttendError::Width);
        }
        let held = self.held_of(session)?;
        let clock = Instant::now();
        let mut held = held.lock().map_err(|_| AttendError::Engine)?;
        let cache = self.cache_at(&mut held, layer, start, tokens)?;
        let rows =
            Tensor::new(tokens, self.hidden, input.to_vec()).map_err(|_| AttendError::Engine)?;
        let output = cache
            .append(&rows, WORKSPACE_BYTES)
            .map_err(|_| AttendError::Engine)?;
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.tokens.fetch_add(tokens as u64, Ordering::Relaxed);
        self.nanos
            .fetch_add(clock.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(output.data().to_vec())
    }
    /// The sessions of one session peer's users, one token each, at the same layer, asked together (`attend_many`): the four projections of the heads run once over all the rows, so
    /// their weights are read once for all of them, and each row is attended against its own session's cache. `asks` are `(session, start, row)` (a row is `hidden` values, `start` is
    /// the length the sender believes the session has, as in `attend`); the sessions must be distinct. The output is the rows of the parts these heads give, one after the other in the
    /// order of `asks`, each the same bit for bit as `attend` gives for that session alone (the projections give per-row results that do not depend on the number of rows). Nothing is
    /// committed unless every row succeeded; a session taken back to its `start` or grown before a failure stays so.
    pub fn attend_many(
        &self,
        layer: usize,
        asks: &[(u64, usize, &[f32])],
    ) -> Result<Vec<f32>, AttendError> {
        if layer >= self.layers.len() {
            return Err(AttendError::Layer);
        }
        if asks.is_empty()
            || asks.len() > mesh_protocol::MAX_BATCH_TOKENS
            || asks.iter().any(|(_, _, row)| row.len() != self.hidden)
        {
            return Err(AttendError::Width);
        }
        // The locks are taken in the order of the session ids, so two asks that share sessions cannot wait for each other; a session twice would wait for itself.
        let mut order: Vec<usize> = (0..asks.len()).collect();
        order.sort_by_key(|&i| asks[i].0);
        if order.windows(2).any(|w| asks[w[0]].0 == asks[w[1]].0) {
            return Err(AttendError::Width);
        }
        let helds: Vec<Arc<Mutex<Held>>> = order
            .iter()
            .map(|&i| self.held_of(asks[i].0))
            .collect::<Result<_, _>>()?;
        let clock = Instant::now();
        let mut guards: Vec<std::sync::MutexGuard<'_, Held>> = helds
            .iter()
            .map(|held| held.lock().map_err(|_| AttendError::Engine))
            .collect::<Result<_, _>>()?;
        for (guard, &i) in guards.iter_mut().zip(&order) {
            self.cache_at(guard, layer, asks[i].1, 1)?;
        }
        // The rows in the order of the sorted sessions; the output is given back in the order of `asks`.
        let mut input = Vec::with_capacity(asks.len() * self.hidden);
        for &i in &order {
            input.extend_from_slice(asks[i].2);
        }
        let rows = Tensor::new(asks.len(), self.hidden, input).map_err(|_| AttendError::Engine)?;
        let (output, pending) = {
            let caches: Vec<&AttentionSession<'static>> = guards
                .iter()
                .map(|g| g.layers[layer].as_ref().ok_or(AttendError::Engine))
                .collect::<Result<_, _>>()?;
            self.layers[layer]
                .attend_next_tokens(&caches, &rows, WORKSPACE_BYTES)
                .map_err(|_| AttendError::Engine)?
        };
        for (row, guard) in guards.iter_mut().enumerate() {
            guard.layers[layer]
                .as_mut()
                .ok_or(AttendError::Engine)?
                .commit(&pending, row)
                .map_err(|_| AttendError::Engine)?;
        }
        let mut out = vec![0f32; asks.len() * self.hidden];
        for (row, &i) in order.iter().enumerate() {
            out[i * self.hidden..(i + 1) * self.hidden]
                .copy_from_slice(&output.data()[row * self.hidden..(row + 1) * self.hidden]);
        }
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.tokens.fetch_add(asks.len() as u64, Ordering::Relaxed);
        self.nanos
            .fetch_add(clock.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(out)
    }
    /// The state of `session`, begun if it is new and there is room for another.
    fn held_of(&self, session: u64) -> Result<Arc<Mutex<Held>>, AttendError> {
        let mut sessions = self.sessions.lock().map_err(|_| AttendError::Engine)?;
        match sessions.get(&session) {
            Some(held) => Ok(Arc::clone(held)),
            None => {
                if sessions.len() >= self.max_sessions {
                    return Err(AttendError::Full);
                }
                let held = Arc::new(Mutex::new(Held {
                    layers: (0..self.layers.len()).map(|_| None).collect(),
                }));
                sessions.insert(session, Arc::clone(&held));
                self.created.fetch_add(1, Ordering::Relaxed);
                Ok(held)
            }
        }
    }
    /// The cache of layer `layer` of a session, begun if it is new, taken back to `start` positions, with room for `tokens` more (it doubles up to the capacity when they do not fit).
    fn cache_at<'a>(
        &self,
        held: &'a mut Held,
        layer: usize,
        start: usize,
        tokens: usize,
    ) -> Result<&'a mut AttentionSession<'static>, AttendError> {
        let slot = &mut held.layers[layer];
        if slot.is_none() {
            *slot = Some(
                self.layers[layer]
                    .session(INITIAL_POSITIONS.min(self.capacity), CACHE_BYTES)
                    .map_err(|_| AttendError::Full)?,
            );
        }
        let cache = slot.as_mut().ok_or(AttendError::Engine)?;
        if start > cache.len() {
            return Err(AttendError::Ahead);
        }
        if start < cache.len() {
            cache.truncate(start).map_err(|_| AttendError::Engine)?;
            self.rollbacks.fetch_add(1, Ordering::Relaxed);
        }
        if cache.len() + tokens > self.capacity {
            return Err(AttendError::Full);
        }
        // The cache doubles (up to the capacity) when this ask does not fit; the positions it holds are kept as they are.
        let needed = cache.len() + tokens;
        if needed > cache.capacity() {
            let grown = needed.max(cache.capacity() * 2).min(self.capacity);
            cache
                .grow(grown, CACHE_BYTES)
                .map_err(|_| AttendError::Full)?;
        }
        Ok(cache)
    }
    /// Forgets the caches of `session`. True when there was one.
    pub fn end(&self, session: u64) -> bool {
        self.sessions
            .lock()
            .is_ok_and(|mut m| m.remove(&session).is_some())
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_engine::{AttentionConfig, RmsNorm};

    fn noise(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as u32) as f32 / 8388608. - 1.
            })
            .collect()
    }
    fn matrix(rows: usize, cols: usize, seed: u64) -> Tensor {
        Tensor::new(rows, cols, noise(rows * cols, seed)).unwrap()
    }
    fn norm(seed: u64) -> RmsNorm {
        RmsNorm::new(noise(8, seed).iter().map(|x| 1. + x * 0.3).collect(), 1e-6).unwrap()
    }
    const CONFIG: AttentionConfig = AttentionConfig {
        query_heads: 8,
        kv_heads: 2,
        rope_theta: 10000.,
        max_positions: 1024,
    };
    /// Two layers of 8 heads of 8 over a hidden size of 32, whole and as `shards` shards each.
    fn model(shards: usize) -> (Vec<CausalAttention>, Vec<Vec<CausalAttention>>) {
        let weights = |layer: u64| {
            [
                matrix(64, 32, layer * 10 + 1),
                matrix(16, 32, layer * 10 + 2),
                matrix(16, 32, layer * 10 + 3),
                matrix(32, 64, layer * 10 + 4),
            ]
        };
        let whole = (0..2u64)
            .map(|l| {
                CausalAttention::new(CONFIG, weights(l), Some(norm(5)), Some(norm(6))).unwrap()
            })
            .collect();
        let parts = (0..shards)
            .map(|s| {
                (0..2u64)
                    .map(|l| {
                        CausalAttention::shard_f32(
                            CONFIG,
                            &weights(l),
                            Some(&norm(5)),
                            Some(&norm(6)),
                            s,
                            shards,
                        )
                        .unwrap()
                    })
                    .collect()
            })
            .collect();
        (whole, parts)
    }

    #[test]
    fn the_shards_of_every_owner_add_up_to_the_layer_across_tokens_and_a_rollback_and_two_sessions_do_not_mix()
     {
        let shards = 4;
        let (whole, parts) = model(shards);
        let owners: Vec<AttentionShards> = parts
            .into_iter()
            .map(|layers| AttentionShards::new(layers, 16, 4).unwrap())
            .collect();
        let mut references = [
            whole[0].session(16, 1 << 20).unwrap(),
            whole[1].session(16, 1 << 20).unwrap(),
        ];
        let ask =
            |session: u64, layer: usize, start: usize, tokens: usize, input: &[f32]| -> Vec<f32> {
                let mut sum = vec![0f32; tokens * 32];
                for owner in &owners {
                    for (s, x) in sum
                        .iter_mut()
                        .zip(owner.attend(session, layer, start, tokens, input).unwrap())
                    {
                        *s += x;
                    }
                }
                sum
            };
        let close = |a: &[f32], b: &[f32]| {
            let scale = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(1.);
            a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-5 * scale)
        };
        let mut len = 0;
        // A prompt of 3, two decode steps, a pass of 4 tokens of which only 1 is kept, a decode step: the owners are asked with `start` = the length of the sender.
        for (n, (tokens, keep)) in [(3, 3), (1, 1), (1, 1), (4, 1), (1, 1)]
            .into_iter()
            .enumerate()
        {
            let input = noise(tokens * 32, 200 + n as u64);
            for (layer, reference) in references.iter_mut().enumerate() {
                let expected = reference
                    .append(&Tensor::new(tokens, 32, input.clone()).unwrap(), 1 << 20)
                    .unwrap();
                let got = ask(7, layer, len, tokens, &input);
                assert!(close(&got, expected.data()), "step {n} layer {layer}");
                // A token of the pass that was not accepted leaves the reference as well.
                reference.truncate(len + keep).unwrap();
            }
            len += keep;
        }
        // The owners hold five positions of the session after the rollback of the pass; a second session has nothing.
        let second = noise(32, 300);
        let other = ask(8, 0, 0, 1, &second);
        let fresh = whole[0].session(16, 1 << 20).unwrap();
        let mut fresh = fresh;
        assert!(close(
            &other,
            fresh
                .append(&Tensor::new(1, 32, second).unwrap(), 1 << 20)
                .unwrap()
                .data()
        ));
        assert_eq!(owners[0].open_sessions(), 2);
        assert!(owners[0].totals().rollbacks >= 1);
        assert!(owners[0].end(7) && !owners[0].end(7));
        assert_eq!(owners[0].open_sessions(), 1);
    }

    #[test]
    fn a_session_grows_past_its_first_cache_and_the_shards_still_add_up_to_the_layer() {
        let (whole, parts) = model(2);
        // A capacity of 600 starts every layer of a session at 256 positions; 36 asks of 16 rows cross 256 and 512 and keep every position as it was.
        let owners: Vec<AttentionShards> = parts
            .into_iter()
            .map(|layers| AttentionShards::new(layers, 600, 2).unwrap())
            .collect();
        let mut reference = whole[0].session(600, 1 << 24).unwrap();
        for n in 0..36usize {
            let input = noise(16 * 32, 400 + n as u64);
            let expected = reference
                .append(&Tensor::new(16, 32, input.clone()).unwrap(), 1 << 24)
                .unwrap();
            let mut sum = vec![0f32; 16 * 32];
            for owner in &owners {
                for (s, x) in sum
                    .iter_mut()
                    .zip(owner.attend(1, 0, n * 16, 16, &input).unwrap())
                {
                    *s += x;
                }
            }
            let scale = expected
                .data()
                .iter()
                .fold(0f32, |m, x| m.max(x.abs()))
                .max(1.);
            assert!(
                sum.iter()
                    .zip(expected.data())
                    .all(|(x, y)| (x - y).abs() <= 1e-4 * scale),
                "ask {n}"
            );
        }
        // 576 positions are held; 16 more fit the capacity of 600 and 16 after that do not.
        let rows = noise(16 * 32, 999);
        owners[0].attend(1, 0, 576, 16, &rows).unwrap();
        assert_eq!(
            owners[0].attend(1, 0, 592, 16, &rows),
            Err(AttendError::Full)
        );
    }

    #[test]
    fn the_rows_of_several_sessions_asked_together_equal_each_asked_alone_bit_for_bit() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let (_, mut a_parts) = model(2);
        let (_, mut b_parts) = model(2);
        let together = AttentionShards::new(a_parts.remove(1), 64, 8).unwrap();
        let alone = AttentionShards::new(b_parts.remove(1), 64, 8).unwrap();
        // Three sessions at different lengths, the ids not in order, both layers.
        let sessions = [30u64, 10, 20];
        let mut lengths = [5usize, 2, 9];
        for (i, &session) in sessions.iter().enumerate() {
            for layer in 0..2 {
                let prefix = noise(lengths[i] * 32, 10 * session + layer as u64);
                let x = together
                    .attend(session, layer, 0, lengths[i], &prefix)
                    .unwrap();
                let y = alone
                    .attend(session, layer, 0, lengths[i], &prefix)
                    .unwrap();
                assert_eq!(bits(&x), bits(&y));
            }
        }
        for step in 0..6usize {
            // At the fourth step the second session is taken back a position, as a pass that keeps fewer guesses does.
            if step == 3 {
                lengths[1] -= 1;
            }
            for layer in 0..2 {
                let rows: Vec<Vec<f32>> = (0..3)
                    .map(|i| noise(32, 1000 + (step * 7 + layer * 3 + i) as u64))
                    .collect();
                let asks: Vec<(u64, usize, &[f32])> = sessions
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| (s, lengths[i], rows[i].as_slice()))
                    .collect();
                let got = together.attend_many(layer, &asks).unwrap();
                let mut want = Vec::new();
                for &(session, start, row) in &asks {
                    want.extend(alone.attend(session, layer, start, 1, row).unwrap());
                }
                assert_eq!(bits(&got), bits(&want), "step {step} layer {layer}");
            }
            for length in &mut lengths {
                *length += 1;
            }
        }
        assert_eq!(together.totals().tokens, alone.totals().tokens);
        assert!(together.totals().calls < alone.totals().calls);
        // Refusals: a session twice, a row of the wrong width, no rows, a layer that is not the model's, a session ahead of its cache; none of them moves any session.
        let row = noise(32, 5);
        let at = |i: usize| (sessions[i], lengths[i], row.as_slice());
        assert_eq!(
            together.attend_many(0, &[at(0), at(0)]),
            Err(AttendError::Width)
        );
        assert_eq!(
            together.attend_many(0, &[(30, lengths[0], &row[..31])]),
            Err(AttendError::Width)
        );
        assert_eq!(together.attend_many(0, &[]), Err(AttendError::Width));
        assert_eq!(together.attend_many(9, &[at(0)]), Err(AttendError::Layer));
        assert_eq!(
            together.attend_many(0, &[at(0), (10, lengths[1] + 1, &row), at(2)]),
            Err(AttendError::Ahead)
        );
        let again = together.attend_many(0, &[at(0), at(1), at(2)]).unwrap();
        let mut want = Vec::new();
        for i in 0..3 {
            want.extend(alone.attend(sessions[i], 0, lengths[i], 1, &row).unwrap());
        }
        assert_eq!(bits(&again), bits(&want));
    }

    #[test]
    fn a_request_out_of_step_or_malformed_is_refused_with_its_own_code_and_leaves_the_session_as_it_was()
     {
        let (_, mut parts) = model(2);
        let owner = AttentionShards::new(parts.remove(0), 4, 2).unwrap();
        let row = noise(32, 1);
        assert_eq!(owner.attend(1, 5, 0, 1, &row), Err(AttendError::Layer));
        assert_eq!(owner.attend(1, 0, 0, 0, &row), Err(AttendError::Width));
        assert_eq!(
            owner.attend(1, 0, 0, 1, &row[..31]),
            Err(AttendError::Width)
        );
        assert_eq!(
            owner.attend(1, 0, 0, 17, &noise(17 * 32, 2)),
            Err(AttendError::Width)
        );
        owner.attend(1, 0, 0, 2, &noise(64, 3)).unwrap();
        // Ahead of the cache; past the capacity; a third session over the limit of two; a value that is not finite.
        assert_eq!(owner.attend(1, 0, 3, 1, &row), Err(AttendError::Ahead));
        assert_eq!(
            owner.attend(1, 0, 2, 3, &noise(96, 4)),
            Err(AttendError::Full)
        );
        owner.attend(2, 0, 0, 1, &row).unwrap();
        assert_eq!(owner.attend(3, 0, 0, 1, &row), Err(AttendError::Full));
        let mut bad = row.clone();
        bad[0] = f32::NAN;
        assert!(owner.attend(2, 0, 1, 1, &bad).is_err());
        // The refusals changed nothing: session 1 still holds two positions and takes the third.
        owner.attend(1, 0, 2, 1, &row).unwrap();
        assert_eq!(AttendError::Ahead.code(), 7);
        assert_eq!(AttendError::Full.code(), 8);
        // `start` 0 begins the session again.
        owner.attend(1, 0, 0, 1, &row).unwrap();
        assert!(AttentionShards::new(Vec::new(), 4, 2).is_err());
    }
}

/// A reading, not a test (`cargo test --release -p mesh-peer --lib --features faer-cpu heads_arithmetic -- --ignored --nocapture`): what one owner of a ring of sixteen takes for the attention of
/// one layer of Qwen3-30B-A3B (two of 32 query heads, one of 4 key and value heads), at the real widths, over the 48 layers in turn (so that the weights are not in the cache), for 1, 3, 5, 9 and 16
/// rows, in BF16 and as the 4,4,5,5 copies, on 1, 2 and 4 threads.
#[cfg(all(test, feature = "faer-cpu"))]
mod arithmetic_reading {
    use super::*;
    use mesh_engine::{AttentionConfig, ProjectionKernel, RmsNorm, bf16::Bf16Tensor};
    use std::time::Instant;

    fn words(rows: usize, cols: usize, seed: u32) -> Vec<u16> {
        (0..rows * cols)
            .map(|i| {
                ((((i as u32).wrapping_mul(2654435761)).wrapping_add(seed.wrapping_mul(97)) >> 16)
                    as u16
                    & 0x807f)
                    | 0x3c00
            })
            .collect()
    }

    fn layers(threads: usize, copies: bool, parts: usize) -> Vec<CausalAttention> {
        layers_with(threads, copies, parts, 256)
    }
    fn layers_with(
        threads: usize,
        copies: bool,
        parts: usize,
        max_positions: usize,
    ) -> Vec<CausalAttention> {
        let config = AttentionConfig {
            query_heads: 32,
            kv_heads: 4,
            rope_theta: 1_000_000.,
            max_positions,
        };
        let matrix = |rows: usize, cols: usize, seed: u32| {
            Bf16Tensor::new(rows, cols, words(rows, cols, seed), rows * cols * 2).unwrap()
        };
        let weights = [
            matrix(4096, 2048, 1),
            matrix(512, 2048, 2),
            matrix(512, 2048, 3),
            matrix(2048, 4096, 4),
        ];
        let norm = RmsNorm::new(vec![1.; 128], 1e-6).unwrap();
        mesh_engine::set_dense_lowbit(if copies { Some([4, 4, 5, 5]) } else { None }).unwrap();
        let out = (0..48)
            .map(|_| {
                let mut layer = CausalAttention::shard_bf16(
                    config,
                    &weights,
                    Some(&norm),
                    Some(&norm),
                    0,
                    parts,
                )
                .unwrap();
                layer.set_projection_kernel(ProjectionKernel::faer_threads(threads).unwrap());
                layer
            })
            .collect();
        mesh_engine::set_dense_lowbit(None).unwrap();
        out
    }

    #[test]
    #[ignore]
    fn heads_arithmetic_of_one_owner_at_the_real_widths() {
        println!(
            "\nowner arithmetic per layer call, microseconds (best of 3 medians of 48 layers x 6 turns), 48 layers in turn"
        );
        for lowered in [false, true] {
            mesh_engine::bf16::set_min_threaded_elements(if lowered { 1 << 17 } else { 1 << 20 });
            for copies in [false, true] {
                for threads in [1usize, 4] {
                    let shards = AttentionShards::new(layers(threads, copies, 16), 64, 4).unwrap();
                    let mut line = format!(
                        "threshold {} | {} | {} thread(s):",
                        if lowered { "131k" } else { "1M  " },
                        if copies { "copies" } else { "BF16  " },
                        threads
                    );
                    for rows in [1usize, 5, 9] {
                        let input: Vec<f32> = (0..rows * 2048)
                            .map(|i| ((i * 7 % 23) as f32 - 11.) / 7.)
                            .collect();
                        let context: Vec<f32> = (0..8 * 2048)
                            .map(|i| ((i * 5 % 17) as f32 - 8.) / 6.)
                            .collect();
                        for layer in 0..48 {
                            shards.attend(1, layer, 0, 8, &context).unwrap();
                        }
                        let mut best = f64::MAX;
                        for _repeat in 0..3 {
                            let mut times = Vec::new();
                            for _turn in 0..6 {
                                for layer in 0..48 {
                                    let clock = Instant::now();
                                    shards.attend(1, layer, 8, rows, &input).unwrap();
                                    times.push(clock.elapsed().as_secs_f64() * 1e6);
                                }
                            }
                            times.sort_by(f64::total_cmp);
                            best = best.min(times[times.len() / 2]);
                        }
                        line += &format!("  {rows:>2} rows {best:>6.0}");
                    }
                    println!("{line}");
                }
            }
        }
        mesh_engine::bf16::set_min_threaded_elements(1 << 20);
    }

    /// The same reading for a ring that splits the heads over 16, 8 and 4 owners (`attention_owners`), on the four threads an owner gives its heads: with fewer owners each takes more
    /// heads (2, 4, 8 of 32) and the session peer moves fewer bytes (each owner is sent the row once and sends a part back: 16, 8 or 4 of each).
    #[test]
    #[ignore]
    fn heads_arithmetic_by_owner_count() {
        println!(
            "\nowner arithmetic per layer call, microseconds (best of 2 medians of 48 layers x 5 turns), 4 threads, threshold 131k"
        );
        mesh_engine::bf16::set_min_threaded_elements(1 << 17);
        for copies in [false, true] {
            for parts in [16usize, 8, 4] {
                let shards = AttentionShards::new(layers(4, copies, parts), 64, 4).unwrap();
                let mut line = format!(
                    "{} | {:>2} owners ({} heads each):",
                    if copies { "copies" } else { "BF16  " },
                    parts,
                    32 / parts
                );
                for rows in [1usize, 5, 9, 16] {
                    let input: Vec<f32> = (0..rows * 2048)
                        .map(|i| ((i * 7 % 23) as f32 - 11.) / 7.)
                        .collect();
                    let context: Vec<f32> = (0..8 * 2048)
                        .map(|i| ((i * 5 % 17) as f32 - 8.) / 6.)
                        .collect();
                    for layer in 0..48 {
                        shards.attend(1, layer, 0, 8, &context).unwrap();
                    }
                    let mut best = f64::MAX;
                    for _repeat in 0..2 {
                        let mut times = Vec::new();
                        for _turn in 0..5 {
                            for layer in 0..48 {
                                let clock = Instant::now();
                                shards.attend(1, layer, 8, rows, &input).unwrap();
                                times.push(clock.elapsed().as_secs_f64() * 1e6);
                            }
                        }
                        times.sort_by(f64::total_cmp);
                        best = best.min(times[times.len() / 2]);
                    }
                    line += &format!("  {rows:>2} rows {best:>6.0}");
                }
                println!("{line}");
            }
        }
        mesh_engine::bf16::set_min_threaded_elements(1 << 20);
    }

    /// A reading, not a test (`cmd /c start "x" /wait /b /affinity F <the test binary> sessions_at_a_long_context --ignored --nocapture` on a laptop, to give the owner four CPUs; it is
    /// `cargo test --release -p mesh-peer --lib --features real-model,faer-cpu --no-run` that names the binary): what one owner of a ring of sixteen takes for the attention of a decode step
    /// (the 48 layers, one token) of each of N sessions that ask at the same time, when each holds 500, 2,000 or 4,000 positions, and what the sessions hold in memory. Each session asks
    /// from its own thread, each ask with one thread of the dense kernel (the owner serves its connections side by side). The cache of a session is filled by asks of 16 rows, as a prompt is;
    /// every decode step is asked with `start` = the context, so the sessions stay at it.
    #[test]
    #[ignore]
    fn sessions_at_a_long_context() {
        mesh_engine::bf16::set_min_threaded_elements(1 << 20);
        let sessions_most = 8usize;
        println!("
one owner of 16 (2 of 32 heads), BF16, one decode step = 48 layer asks of one token; sessions ask from one thread each");
        for context in [500usize, 2000, 4000] {
            let shards = AttentionShards::new(layers_with(1, false, 16, 4096), 4096, 16).unwrap();
            let filled = Instant::now();
            std::thread::scope(|scope| {
                for session in 0..sessions_most as u64 {
                    let shards = &shards;
                    scope.spawn(move || {
                        let mut at = 0;
                        while at < context {
                            let rows = 16.min(context - at);
                            let input: Vec<f32> = (0..rows * 2048)
                                .map(|i| {
                                    (((i as u64 + at as u64 + session) * 7 % 23) as f32 - 11.) / 7.
                                })
                                .collect();
                            for layer in 0..48 {
                                shards.attend(session, layer, at, rows, &input).unwrap();
                            }
                            at += rows;
                        }
                    });
                }
            });
            let held = shards.held_bytes();
            println!(
                "context {context:>5}: {sessions_most} sessions filled in {:.1} s, held {:.0} MiB ({:.1} MiB a session)",
                filled.elapsed().as_secs_f64(),
                held as f64 / 1048576.,
                held as f64 / 1048576. / sessions_most as f64
            );
            for sessions in [1usize, 2, 4, 8] {
                let steps = 8usize;
                let wall = Instant::now();
                let mut per_step: Vec<f64> = Vec::new();
                std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..sessions as u64)
                        .map(|session| {
                            let shards = &shards;
                            scope.spawn(move || {
                                let input: Vec<f32> = (0..2048)
                                    .map(|i| (((i as u64 + session) * 5 % 17) as f32 - 8.) / 6.)
                                    .collect();
                                let mut times = Vec::new();
                                for _ in 0..steps {
                                    let clock = Instant::now();
                                    for layer in 0..48 {
                                        shards.attend(session, layer, context, 1, &input).unwrap();
                                    }
                                    times.push(clock.elapsed().as_secs_f64() * 1e3);
                                }
                                times
                            })
                        })
                        .collect();
                    for handle in handles {
                        per_step.extend(handle.join().unwrap());
                    }
                });
                let total = wall.elapsed().as_secs_f64();
                per_step.sort_by(f64::total_cmp);
                println!(
                    "  {sessions} session(s) at once: a step takes {:.1} ms (median), {:.1} ms (worst); {:.0} steps a second together, {:.1} a second each",
                    per_step[per_step.len() / 2],
                    per_step[per_step.len() - 1],
                    (sessions * steps) as f64 / total,
                    steps as f64 / total
                );
            }
        }
    }

    /// A reading, not a test (as `sessions_at_a_long_context`, pinned the same way): the owner as the product runs it (the dense kernel on 4 threads, the threshold of the threaded
    /// kernel at 131k elements), asked for the same decode step of N sessions in two ways, alternately and three times each so that a drift of the laptop shows: N threads each
    /// asking its own session one row at a time (`attend`, as N connections do), or one thread asking the rows of the N sessions together (`attend_many`). First the rows of 8
    /// sessions asked together are compared, bit for bit, with the same sessions asked one at a time.
    #[test]
    #[ignore]
    fn sessions_asked_together_or_one_at_a_time() {
        mesh_engine::bf16::set_min_threaded_elements(1 << 17);
        println!(
            "\none owner of 16 (2 of 32 heads), BF16, dense kernel on 4 threads; a decode step = 48 layer requests; medians of 3 alternating runs of 6 steps"
        );
        for context in [500usize, 2000, 4000] {
            let shards = AttentionShards::new(layers_with(4, false, 16, 4096), 4096, 16).unwrap();
            let sessions_most = 8usize;
            std::thread::scope(|scope| {
                for session in 0..sessions_most as u64 {
                    let shards = &shards;
                    scope.spawn(move || {
                        let mut at = 0;
                        while at < context {
                            let rows = 16.min(context - at);
                            let input: Vec<f32> = (0..rows * 2048)
                                .map(|i| {
                                    (((i as u64 + at as u64 + session) * 7 % 23) as f32 - 11.) / 7.
                                })
                                .collect();
                            for layer in 0..48 {
                                shards.attend(session, layer, at, rows, &input).unwrap();
                            }
                            at += rows;
                        }
                    });
                }
            });
            let rows_of = |session: u64| -> Vec<f32> {
                (0..2048)
                    .map(|i| (((i as u64 + session) * 5 % 17) as f32 - 8.) / 6.)
                    .collect()
            };
            for layer in [17usize, 47] {
                let rows: Vec<Vec<f32>> = (0..sessions_most as u64).map(rows_of).collect();
                let asks: Vec<(u64, usize, &[f32])> = rows
                    .iter()
                    .enumerate()
                    .map(|(i, r)| (i as u64, context, r.as_slice()))
                    .collect();
                let together = shards.attend_many(layer, &asks).unwrap();
                let mut alone = Vec::new();
                for &(session, start, row) in &asks {
                    alone.extend(shards.attend(session, layer, start, 1, row).unwrap());
                }
                assert!(
                    together
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(alone.iter().map(|x| x.to_bits())),
                    "layer {layer}: the rows asked together differ from the rows asked alone"
                );
            }
            println!(
                "context {context:>5}: the rows of 8 sessions asked together are the same bits as asked alone"
            );
            let steps = 6usize;
            for sessions in [1usize, 2, 4, 8] {
                let (mut alone_rates, mut together_rates) = (Vec::new(), Vec::new());
                for _round in 0..3 {
                    let clock = Instant::now();
                    std::thread::scope(|scope| {
                        for session in 0..sessions as u64 {
                            let shards = &shards;
                            let row = rows_of(session);
                            scope.spawn(move || {
                                for _ in 0..steps {
                                    for layer in 0..48 {
                                        shards.attend(session, layer, context, 1, &row).unwrap();
                                    }
                                }
                            });
                        }
                    });
                    alone_rates.push((sessions * steps) as f64 / clock.elapsed().as_secs_f64());
                    let rows: Vec<Vec<f32>> = (0..sessions as u64).map(rows_of).collect();
                    let asks: Vec<(u64, usize, &[f32])> = rows
                        .iter()
                        .enumerate()
                        .map(|(i, r)| (i as u64, context, r.as_slice()))
                        .collect();
                    let clock = Instant::now();
                    for _ in 0..steps {
                        for layer in 0..48 {
                            shards.attend_many(layer, &asks).unwrap();
                        }
                    }
                    together_rates.push((sessions * steps) as f64 / clock.elapsed().as_secs_f64());
                }
                alone_rates.sort_by(f64::total_cmp);
                together_rates.sort_by(f64::total_cmp);
                println!(
                    "  {sessions} session(s): one at a time {:>5.0} steps a second together ({:.1} each); asked together {:>5.0} ({:.1} each); {:.2} times",
                    alone_rates[1],
                    alone_rates[1] / sessions as f64,
                    together_rates[1],
                    together_rates[1] / sessions as f64,
                    together_rates[1] / alone_rates[1]
                );
            }
        }
        mesh_engine::bf16::set_min_threaded_elements(1 << 20);
    }
}
