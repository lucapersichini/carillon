//! The expert calls of an owner through one gate (laboratory, ADR 0096). Every connection of an owner runs its expert calls itself, at the same time as the
//! others; here they can be counted (`Count`, nothing else changes), run one at a time in the order they arrive (`Serial`), or run one at a time with the
//! queued calls for the same expert of other connections taken into the same pass (`Grouped`): the weights are then read for all the tokens at once, and every
//! row of the result is bit-identical to the expert run on that token alone. A thread that finds no pass running becomes the one that runs the next pass, for
//! its own call or for another's.
use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

/// What the gate does with the calls that reach it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Combining {
    /// Count the calls per expert and run them as before.
    Count,
    /// One pass at a time, calls in arrival order.
    Serial,
    /// One pass at a time; the queued calls for the expert of the first one go in the same pass.
    Grouped,
}

impl Combining {
    pub fn name(self) -> &'static str {
        match self {
            Self::Count => "count",
            Self::Serial => "serial",
            Self::Grouped => "group",
        }
    }
}

/// What the gate saw: the calls, the passes, how many calls went in a pass, and for each expert its calls and tokens.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CombineReport {
    pub mode: &'static str,
    pub calls: u64,
    pub passes: u64,
    /// Passes with 1, 2, 3, 4, 5 to 8 and more than 8 calls.
    pub calls_per_pass: [u64; 6],
    /// `(expert, calls, tokens)` of every expert that was called.
    pub experts: Vec<(u32, u64, u64)>,
}

type Reply = Result<Vec<f32>, (io::ErrorKind, String)>;

/// What runs an expert for the gate: `(expert, rows, number of rows)` to the rows of its output.
pub type ExpertFn<'a> = dyn Fn(usize, &[f32], usize) -> io::Result<Vec<f32>> + 'a;

struct Slot {
    reply: Mutex<Option<Reply>>,
}

struct Entry {
    expert: usize,
    tokens: usize,
    input: Vec<f32>,
    slot: Arc<Slot>,
}

#[derive(Default)]
struct State {
    queue: VecDeque<Entry>,
    running: bool,
    report: CombineReport,
    experts: BTreeMap<u32, (u64, u64)>,
}

pub struct Combiner {
    mode: Combining,
    state: Mutex<State>,
    wake: Condvar,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn bucket(calls: usize) -> usize {
    match calls {
        1..=4 => calls - 1,
        5..=8 => 4,
        _ => 5,
    }
}

impl Combiner {
    pub fn new(mode: Combining) -> Self {
        Self {
            mode,
            state: Mutex::new(State {
                report: CombineReport {
                    mode: mode.name(),
                    ..CombineReport::default()
                },
                ..State::default()
            }),
            wake: Condvar::new(),
        }
    }

    pub fn mode(&self) -> Combining {
        self.mode
    }

    pub fn report(&self) -> CombineReport {
        let st = lock(&self.state);
        let mut report = st.report.clone();
        report.experts = st.experts.iter().map(|(&e, &(c, t))| (e, c, t)).collect();
        report
    }

    fn record(&self, st: &mut State, group: &[Entry]) {
        st.report.passes += 1;
        st.report.calls += group.len() as u64;
        st.report.calls_per_pass[bucket(group.len())] += 1;
        for entry in group {
            let e = st.experts.entry(entry.expert as u32).or_default();
            e.0 += 1;
            e.1 += entry.tokens as u64;
        }
    }

    /// Runs `tokens` rows of `input` through `expert` with `execute(expert, inputs, tokens)`, the way the mode says.
    pub fn run(
        &self,
        execute: &ExpertFn<'_>,
        expert: usize,
        input: &[f32],
        tokens: usize,
    ) -> io::Result<Vec<f32>> {
        if self.mode == Combining::Count {
            let result = execute(expert, input, tokens);
            let one = Entry {
                expert,
                tokens,
                input: Vec::new(),
                slot: Arc::new(Slot {
                    reply: Mutex::new(None),
                }),
            };
            let mut st = lock(&self.state);
            self.record(&mut st, std::slice::from_ref(&one));
            return result;
        }
        let slot = Arc::new(Slot {
            reply: Mutex::new(None),
        });
        lock(&self.state).queue.push_back(Entry {
            expert,
            tokens,
            input: input.to_vec(),
            slot: Arc::clone(&slot),
        });
        loop {
            let mut st = lock(&self.state);
            if let Some(reply) = lock(&slot.reply).take() {
                return reply.map_err(|(kind, message)| io::Error::new(kind, message));
            }
            if st.running {
                // The pass in flight fills the slots, then clears `running` under this lock and wakes every waiter.
                drop(self.wake.wait(st).unwrap_or_else(|e| e.into_inner()));
                continue;
            }
            let Some(first) = st.queue.pop_front() else {
                // Our entry was taken by a pass that finished between the checks: look at the slot again.
                continue;
            };
            st.running = true;
            let mut group = vec![first];
            if self.mode == Combining::Grouped {
                let mut total = group[0].tokens;
                let mut rest = VecDeque::with_capacity(st.queue.len());
                while let Some(next) = st.queue.pop_front() {
                    if next.expert == group[0].expert
                        && total + next.tokens <= mesh_engine::bf16::MAX_EXPERT_TOKENS
                    {
                        total += next.tokens;
                        group.push(next);
                    } else {
                        rest.push_back(next);
                    }
                }
                st.queue = rest;
            }
            drop(st);
            let total: usize = group.iter().map(|e| e.tokens).sum();
            let stacked: Vec<f32> = if group.len() == 1 {
                std::mem::take(&mut group[0].input)
            } else {
                group.iter().flat_map(|e| e.input.iter().copied()).collect()
            };
            let result = execute(group[0].expert, &stacked, total);
            let mut offset = 0;
            for entry in &group {
                let reply: Reply = match &result {
                    Ok(out) if total > 0 && out.len() % total == 0 => {
                        let width = out.len() / total;
                        Ok(out[offset * width..(offset + entry.tokens) * width].to_vec())
                    }
                    Ok(_) => Err((io::ErrorKind::InvalidData, "expert output width".into())),
                    Err(e) => Err((e.kind(), e.to_string())),
                };
                offset += entry.tokens;
                *lock(&entry.slot.reply) = Some(reply);
            }
            let mut st = lock(&self.state);
            self.record(&mut st, &group);
            st.running = false;
            drop(st);
            self.wake.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// An expert whose row of output is `expert * 1000 + input` per value, so a row can be told from every other.
    fn fake<'a>(
        passes: &'a AtomicUsize,
        tokens_seen: &'a AtomicUsize,
    ) -> impl Fn(usize, &[f32], usize) -> io::Result<Vec<f32>> + Sync + 'a {
        move |expert, input, tokens| {
            passes.fetch_add(1, Ordering::SeqCst);
            tokens_seen.fetch_add(tokens, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(2));
            Ok(input.iter().map(|v| expert as f32 * 1000. + v).collect())
        }
    }

    #[test]
    fn every_caller_gets_its_own_rows_in_every_mode_and_grouping_runs_fewer_passes() {
        for mode in [Combining::Count, Combining::Serial, Combining::Grouped] {
            let gate = Combiner::new(mode);
            let (passes, seen) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let execute = fake(&passes, &seen);
            std::thread::scope(|scope| {
                for caller in 0..12usize {
                    let (gate, execute) = (&gate, &execute);
                    scope.spawn(move || {
                        for round in 0..20usize {
                            // Two experts, so that calls meet in the queue; two rows for some callers.
                            let expert = (caller + round) % 2;
                            let tokens = 1 + caller % 2;
                            let input: Vec<f32> = (0..tokens * 4)
                                .map(|i| (caller * 100 + round * 10 + i) as f32)
                                .collect();
                            let out = gate.run(execute, expert, &input, tokens).unwrap();
                            let want: Vec<f32> =
                                input.iter().map(|v| expert as f32 * 1000. + v).collect();
                            assert_eq!(out, want, "{mode:?} caller {caller} round {round}");
                        }
                    });
                }
            });
            let report = gate.report();
            assert_eq!(report.calls, 12 * 20, "{mode:?}");
            assert_eq!(report.experts.iter().map(|e| e.1).sum::<u64>(), 240);
            assert_eq!(passes.load(Ordering::SeqCst) as u64, report.passes);
            assert_eq!(report.calls_per_pass.iter().sum::<u64>(), report.passes);
            match mode {
                Combining::Grouped => assert!(
                    report.passes < 240,
                    "grouped: {} passes for 240 calls",
                    report.passes
                ),
                _ => assert_eq!(report.passes, 240, "{mode:?} runs one pass a call"),
            }
        }
    }

    #[test]
    fn an_error_reaches_every_caller_of_the_pass_and_the_gate_carries_on() {
        let gate = Combiner::new(Combining::Grouped);
        let failing = |_: usize, _: &[f32], _: usize| -> io::Result<Vec<f32>> {
            Err(io::Error::new(io::ErrorKind::WouldBlock, "busy"))
        };
        let error = gate.run(&failing, 3, &[1., 2.], 1).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
        let good = |_: usize, i: &[f32], _: usize| -> io::Result<Vec<f32>> { Ok(i.to_vec()) };
        assert_eq!(gate.run(&good, 3, &[5., 6.], 1).unwrap(), vec![5., 6.]);
    }
}
