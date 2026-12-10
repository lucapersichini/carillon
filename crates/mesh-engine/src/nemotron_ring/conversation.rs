//! A CONVERSATION kept open on the ring (2026-11-27): the node keeps what it has read (the Mamba-2 states and the attention caches), so a turn reads only the text added to it, not the whole history again; points of the
//! conversation can be saved and gone back to (`mark`, `back`): the saved start of a prompt (instructions and tools) is read once and reused, and a try that did not work is undone without reading again.
//!
//! Every node of the ring runs the same `Command`s in the same order on its own share. The first node (index 0) has the command and hands it to the others over the ring's own links (`share_command`).
//!
//! What is read: the tokens added since the last turn, after the last token the ring wrote (`pending`: a token is written before it is read). A long addition is read in passes of at most `pass_rows` rows. The saved points are
//! a copy of the Mamba-2 states (a few MB a node at the real widths) and the lengths of the attention caches, which only ever grow after them; going back to a point forgets the points saved after it.
use super::{HeadRows, NodeLayer, NodeMtp, RingNode};
use crate::allreduce::{Exchange, Wire, butterfly_sum};
use crate::choice::Choice;
use crate::mamba2::Mamba2State;
use crate::{EngineError, Result};

/// Where a node's sequence is, to go back to.
#[derive(Clone, Debug)]
pub struct RingSnapshot {
    /// The Mamba-2 states, layer by layer and share by share.
    mamba: Vec<Mamba2State>,
    /// The lengths of the attention caches (keys, values), layer by layer, the draft layer's after them when the node has one.
    attention: Vec<(usize, usize)>,
    positions: usize,
}

impl RingSnapshot {
    pub fn positions(&self) -> usize {
        self.positions
    }
    /// Bytes this saved point holds.
    pub fn bytes(&self) -> usize {
        self.mamba.iter().map(Mamba2State::bytes).sum()
    }
}

impl RingNode {
    /// The attention caches of the node, in the order of a snapshot's.
    fn caches(&mut self) -> Vec<(&mut Vec<f32>, &mut Vec<f32>)> {
        let mtp = match self.mtp.as_mut() {
            Some(NodeMtp {
                attention: NodeLayer::Attention { keys, values, .. },
                ..
            }) => Some((keys, values)),
            _ => None,
        };
        self.layers
            .iter_mut()
            .filter_map(|layer| match layer {
                NodeLayer::Attention { keys, values, .. } => Some((keys, values)),
                _ => None,
            })
            .chain(mtp)
            .collect()
    }

    /// This node's sequence as it is now.
    pub fn snapshot(&mut self) -> RingSnapshot {
        let mamba = self
            .layers
            .iter()
            .filter_map(|layer| match layer {
                NodeLayer::Mamba { shards } => Some(shards),
                _ => None,
            })
            .flatten()
            .map(|shard| shard.state().clone())
            .collect();
        let attention = self
            .caches()
            .iter()
            .map(|(keys, values)| (keys.len(), values.len()))
            .collect();
        RingSnapshot {
            mamba,
            attention,
            positions: self.positions,
        }
    }

    /// Takes the node back to a point it was at. The point must be of this node's sequence and not ahead of it; nothing after a failed call has changed.
    pub fn restore(&mut self, to: &RingSnapshot) -> Result<()> {
        let refuse = || {
            Err(EngineError::InvalidConfig(
                "a saved point that is not of this sequence, or ahead of it",
            ))
        };
        if to.positions > self.positions {
            return refuse();
        }
        let caches = self.caches();
        if caches.len() != to.attention.len()
            || caches
                .iter()
                .zip(&to.attention)
                .any(|((keys, values), &(k, v))| keys.len() < k || values.len() < v)
        {
            return refuse();
        }
        let shards: usize = self
            .layers
            .iter()
            .map(|layer| {
                if let NodeLayer::Mamba { shards } = layer {
                    shards.len()
                } else {
                    0
                }
            })
            .sum();
        if shards != to.mamba.len() {
            return refuse();
        }
        let mut states = to.mamba.iter();
        for layer in &mut self.layers {
            if let NodeLayer::Mamba { shards } = layer {
                for shard in shards {
                    shard.set_state(states.next().expect("counted").clone())?;
                }
            }
        }
        for ((keys, values), &(k, v)) in self.caches().into_iter().zip(&to.attention) {
            keys.truncate(k);
            values.truncate(v);
        }
        self.positions = to.positions;
        self.last_rows = 0;
        self.last_hidden.clear();
        Ok(())
    }
}

/// What a conversation needs of a node of a ring, whatever its model: reading tokens, writing the next one, saving the point reached and going back to it.
pub trait RingSequence {
    /// A saved point of the node's sequence.
    type Saved: Clone;
    /// Reads `ids` and writes nothing.
    fn read_tokens<E: Exchange>(&mut self, ids: &[u32], link: &mut E, wire: Wire) -> Result<()>;
    /// Reads `ids` and gives the token that follows the last of them (the head is read for that row only).
    fn token_after_all<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<u32>;
    /// Reads one token and gives the one that follows it.
    fn token_after_one<E: Exchange>(&mut self, id: u32, link: &mut E, wire: Wire) -> Result<u32>;
    /// Reads `id` and `guess`, a guess of the token after `id`, as `Qwen36Node::next_after_guess`: the token after `id` and, when the guess was right, the one after the guess (then both are read). A node without it
    /// reads `id` alone.
    fn token_after_guess<E: Exchange>(
        &mut self,
        id: u32,
        guess: u32,
        link: &mut E,
        wire: Wire,
    ) -> Result<(u32, Option<u32>)> {
        let _ = guess;
        Ok((self.token_after_one(id, link, wire)?, None))
    }
    /// Writes on from `id` (the token that follows what was read) with the node's own draft head, as `Qwen36Node::draft_round`: the tokens written (at most `most`, never drafting past a token of `stop`), with `id` and
    /// all of them but the last read. `None` where the node has no head or makes no drafts now: `id` is then read as usual.
    fn tokens_after_drafts<E: Exchange>(
        &mut self,
        id: u32,
        most: usize,
        stop: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<Option<Vec<u32>>> {
        let _ = (id, most, stop, link, wire);
        Ok(None)
    }
    fn save_point(&mut self) -> Self::Saved;
    fn go_back(&mut self, to: &Self::Saved) -> Result<()>;
    fn start_over(&mut self);
}

impl RingSequence for RingNode {
    type Saved = RingSnapshot;
    fn read_tokens<E: Exchange>(&mut self, ids: &[u32], link: &mut E, wire: Wire) -> Result<()> {
        self.forward_with(ids, link, wire, None, HeadRows::Last)
            .map(drop)
    }
    fn token_after_all<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<u32> {
        self.next_token_after(ids, link, wire, None)
    }
    fn token_after_one<E: Exchange>(&mut self, id: u32, link: &mut E, wire: Wire) -> Result<u32> {
        Ok(self.next_tokens(&[id], link, wire)?[0])
    }
    fn save_point(&mut self) -> RingSnapshot {
        self.snapshot()
    }
    fn go_back(&mut self, to: &RingSnapshot) -> Result<()> {
        self.restore(to)
    }
    fn start_over(&mut self) {
        self.reset();
    }
}

/// What a turn wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reply {
    pub tokens: usize,
    /// Whether it ended at one of the stop tokens (else at the most tokens asked).
    pub stopped: bool,
}

/// A guess of the token that follows `read` followed by `last`: what came after the last earlier place where the last 3 tokens (else 2, else 1) were, if there is one. Every node of a ring guesses the same from the same.
pub fn lookup_guess(read: &[u32], last: u32) -> Option<u32> {
    let at = |i: usize| if i == read.len() { last } else { read[i] };
    let len = read.len() + 1;
    for n in (1..=3_usize).rev() {
        if len <= n {
            continue;
        }
        // an earlier run of the last `n`: its first token before the last run's
        if let Some(start) = (0..len - n)
            .rev()
            .find(|&start| (0..n).all(|k| at(start + k) == at(len - n + k)))
        {
            return Some(at(start + n));
        }
    }
    None
}

/// One conversation of a node: the node holds what was read; this holds what it has not read yet and the saved points. Every node of the ring does the same calls in the same order.
pub struct Conversation<N: RingSequence = RingNode> {
    /// The last token the ring wrote and has not read.
    pending: Option<u32>,
    /// Every token read, for the guesses (`set_guessing`).
    read: Vec<u32>,
    marks: Vec<(N::Saved, Option<u32>, usize)>,
    pass_rows: usize,
    guessing: bool,
    /// Guesses made, and those that were right.
    guesses: (u64, u64),
}

impl<N: RingSequence> Conversation<N> {
    /// A new conversation that reads a long addition in passes of at most `pass_rows` rows (at least 1). The node must be at the start of a sequence (`RingNode::reset`).
    pub fn new(pass_rows: usize) -> Self {
        Self {
            pending: None,
            read: Vec::new(),
            marks: Vec::new(),
            pass_rows: pass_rows.max(1),
            guessing: false,
            guesses: (0, 0),
        }
    }

    /// While writing, guess the next token from what has been read (`lookup_guess`) and read it overlapped with the token before it (`RingSequence::token_after_guess`): the same tokens, fewer waits where the
    /// guesses are right. Off by default; the same on every node.
    pub fn set_guessing(&mut self, on: bool) {
        self.guessing = on;
    }

    /// What it holds besides the node's own sequence: the token written and not read, and every token read.
    pub(crate) fn kept(&self) -> (Option<u32>, &[u32]) {
        (self.pending, &self.read)
    }

    /// Takes what `kept` gave for a sequence put back in the node; the saved points, which are of the sequence before, are forgotten.
    pub(crate) fn put(&mut self, pending: Option<u32>, read: Vec<u32>) {
        self.pending = pending;
        self.read = read;
        self.marks.clear();
    }

    /// The guesses made since the start, and how many were right.
    pub fn guesses(&self) -> (u64, u64) {
        self.guesses
    }

    /// The pending token was read, in a pass the conversation did not run itself (several conversations written together), and `next` follows it.
    pub(crate) fn wrote(&mut self, next: u32) {
        if let Some(read) = self.pending.replace(next) {
            self.read.push(read);
        }
    }

    /// Whether the ring has written a token it has not read: a turn may then add nothing and write on.
    pub fn pending(&self) -> Option<u32> {
        self.pending
    }

    pub fn marks(&self) -> usize {
        self.marks.len()
    }

    /// What a turn that adds `ids` has to read: the token written and not read, if there is one, then `ids`.
    pub(crate) fn take(&mut self, ids: &[u32]) -> Vec<u32> {
        self.pending
            .take()
            .into_iter()
            .chain(ids.iter().copied())
            .collect()
    }

    /// `ids`, of what `take` gave, were read in passes the conversation did not run itself (a turn read in pieces).
    pub(crate) fn was_read(&mut self, ids: &[u32]) {
        self.read.extend_from_slice(ids);
    }

    /// Reads `ids` and writes nothing.
    pub fn read<E: Exchange>(
        &mut self,
        node: &mut N,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<()> {
        let all = self.take(ids);
        for pass in all.chunks(self.pass_rows) {
            node.read_tokens(pass, link, wire)?;
            self.read.extend_from_slice(pass);
        }
        Ok(())
    }

    /// Reads `ids` and writes up to `max_new` tokens (at least 1), ending after the first of `stop`. Each token goes to `token` as soon as the ring has it.
    #[allow(clippy::too_many_arguments)]
    pub fn reply<E: Exchange>(
        &mut self,
        node: &mut N,
        ids: &[u32],
        max_new: usize,
        stop: &[u32],
        link: &mut E,
        wire: Wire,
        token: &mut dyn FnMut(u32),
    ) -> Result<Reply> {
        if max_new == 0 {
            return Err(EngineError::InvalidConfig(
                "a reply writes at least one token (read the text instead)",
            ));
        }
        if ids.is_empty() && self.pending.is_none() {
            return Err(EngineError::InvalidConfig(
                "nothing to write on from: the conversation is empty",
            ));
        }
        let all = self.take(ids);
        // all but the last pass is read; the last gives the first token written
        let last_pass = (all.len() - 1) / self.pass_rows * self.pass_rows;
        for pass in all[..last_pass].chunks(self.pass_rows) {
            node.read_tokens(pass, link, wire)?;
            self.read.extend_from_slice(pass);
        }
        let mut last = node.token_after_all(&all[last_pass..], link, wire)?;
        self.read.extend_from_slice(&all[last_pass..]);
        token(last);
        let mut written = 1;
        while written < max_new && !stop.contains(&last) {
            let (next, more) = self.step(node, last, max_new - written, stop, link, wire, token)?;
            written += more;
            last = next;
        }
        self.pending = Some(last);
        Ok(Reply {
            tokens: written,
            stopped: stop.contains(&last),
        })
    }

    /// One step of a turn already under way, for a turn served beside others: reads the token written and not read and writes at most `max` more (at least 1), as one round of `reply` does. What the step wrote.
    pub(crate) fn write_on<E: Exchange>(
        &mut self,
        node: &mut N,
        max: usize,
        stop: &[u32],
        link: &mut E,
        wire: Wire,
        token: &mut dyn FnMut(u32),
    ) -> Result<Reply> {
        let Some(last) = self.pending.take().filter(|_| max > 0) else {
            return Err(EngineError::InvalidConfig("nothing to write on from"));
        };
        let (last, written) = self.step(node, last, max, stop, link, wire, token)?;
        self.pending = Some(last);
        Ok(Reply {
            tokens: written,
            stopped: stop.contains(&last),
        })
    }

    /// Reads `last`, the token written and not read, and writes at least one token and at most `left` (at least 1): the node's drafts when it makes some, else a guess, else the one token. The last token written and
    /// how many.
    #[allow(clippy::too_many_arguments)]
    fn step<E: Exchange>(
        &mut self,
        node: &mut N,
        last: u32,
        left: usize,
        stop: &[u32],
        link: &mut E,
        wire: Wire,
        token: &mut dyn FnMut(u32),
    ) -> Result<(u32, usize)> {
        // the node's own drafts first, when it makes some
        if let Some(tokens) = node.tokens_after_drafts(last, left, stop, link, wire)? {
            self.read.push(last);
            self.read.extend_from_slice(&tokens[..tokens.len() - 1]);
            for &drafted in &tokens {
                token(drafted);
            }
            return Ok((tokens[tokens.len() - 1], tokens.len()));
        }
        // a guess only where two more tokens may be written, and never a stop (the turn would end before it is read)
        let guess = if self.guessing && left > 1 {
            lookup_guess(&self.read, last).filter(|g| !stop.contains(g))
        } else {
            None
        };
        let (next, after) = match guess {
            Some(guess) => {
                let (next, after) = node.token_after_guess(last, guess, link, wire)?;
                self.guesses.0 += 1;
                self.guesses.1 += u64::from(after.is_some());
                (next, after)
            }
            None => (node.token_after_one(last, link, wire)?, None),
        };
        self.read.push(last);
        token(next);
        match after {
            Some(after) => {
                self.read.push(next);
                token(after);
                Ok((after, 2))
            }
            None => Ok((next, 1)),
        }
    }

    /// Saves the point the conversation is at; the number goes to `back`.
    pub fn mark(&mut self, node: &mut N) -> usize {
        self.marks
            .push((node.save_point(), self.pending, self.read.len()));
        self.marks.len() - 1
    }

    /// Goes back to a saved point; the points saved after it are forgotten.
    pub fn back(&mut self, node: &mut N, mark: usize) -> Result<()> {
        let (to, pending, read) = self
            .marks
            .get(mark)
            .ok_or(EngineError::InvalidConfig("no saved point of that number"))?;
        node.go_back(to)?;
        self.pending = *pending;
        self.read.truncate(*read);
        self.marks.truncate(mark + 1);
        Ok(())
    }

    /// Starts again with an empty conversation.
    pub fn reset(&mut self, node: &mut N) {
        node.start_over();
        self.pending = None;
        self.read.clear();
        self.marks.clear();
    }
}

/// What the first node asks every node to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    /// Nothing: said now and then while waiting, so that no link takes the silence for a lost partner.
    Idle,
    Read {
        ids: Vec<u32>,
    },
    /// Reads `ids` and writes, each token chosen as `choice` says (a node that cannot draw takes the likeliest).
    Reply {
        ids: Vec<u32>,
        max_new: usize,
        stop: Vec<u32>,
        choice: Choice,
    },
    Mark,
    Back {
        mark: usize,
    },
    Reset,
    Quit,
    /// Writes what the ring has read to each node's disk under `name` (ASCII).
    Save {
        name: Vec<u8>,
    },
    /// Takes it back from each node's disk.
    Load {
        name: Vec<u8>,
    },
    /// Puts the ring to work on another conversation (a node that holds several).
    Switch {
        conversation: usize,
    },
    /// Forgets a conversation held aside.
    Close {
        conversation: usize,
    },
    /// Writes several conversations at once: each reads its `append` first (a turn at a time), then they write together.
    Together {
        appends: Vec<(usize, Vec<u32>)>,
        max_new: usize,
        stop: Vec<u32>,
    },
    /// A turn of a conversation served beside the turns under way: it reads `ids` in pieces while the others write, then writes with them, each token chosen as `choice` says.
    Turn {
        conversation: usize,
        ids: Vec<u32>,
        max_new: usize,
        stop: Vec<u32>,
        choice: Choice,
    },
    /// One step of the turns under way: those that write write on, and with `read` (or when none writes) a piece of a text waiting to be read is read.
    Step {
        read: bool,
    },
}

/// The largest count a command's header carries exactly in a float32.
const MOST: usize = 1 << 22;

fn encode(command: &Command) -> Result<([f32; 5], Vec<f32>)> {
    let name: Vec<u32> = match command {
        Command::Save { name } | Command::Load { name } => {
            name.iter().map(|&b| u32::from(b)).collect()
        }
        // every conversation: its number, the count of its tokens, its tokens
        Command::Together { appends, .. } => appends
            .iter()
            .flat_map(|(k, ids)| {
                [*k as u32, ids.len() as u32]
                    .into_iter()
                    .chain(ids.iter().copied())
            })
            .collect(),
        _ => Vec::new(),
    };
    let (op, ids, stop, max_new, argument): (u32, &[u32], &[u32], usize, usize) = match command {
        Command::Save { .. } => (7, &name, &[], 0, 0),
        Command::Load { .. } => (8, &name, &[], 0, 0),
        Command::Idle => (0, &[], &[], 0, 0),
        Command::Read { ids } => (1, ids, &[], 0, 0),
        Command::Reply {
            ids, max_new, stop, ..
        } => (2, ids, stop, *max_new, 0),
        Command::Mark => (3, &[], &[], 0, 0),
        Command::Back { mark } => (4, &[], &[], 0, *mark),
        Command::Reset => (5, &[], &[], 0, 0),
        Command::Quit => (6, &[], &[], 0, 0),
        Command::Switch { conversation } => (9, &[], &[], 0, *conversation),
        Command::Close { conversation } => (10, &[], &[], 0, *conversation),
        Command::Together {
            appends,
            max_new,
            stop,
        } => (11, &name, stop, *max_new, appends.len()),
        Command::Turn {
            conversation,
            ids,
            max_new,
            stop,
            ..
        } => (12, ids, stop, *max_new, *conversation),
        Command::Step { read } => (13, &[], &[], 0, usize::from(*read)),
    };
    if ids.len() > MOST
        || stop.len() > MOST
        || max_new > MOST
        || argument > MOST
        || ids.iter().chain(stop).any(|&t| t as usize > MOST)
    {
        return Err(EngineError::InvalidConfig(
            "a command too large to hand to the ring",
        ));
    }
    let header = [
        op as f32,
        ids.len() as f32,
        max_new as f32,
        stop.len() as f32,
        argument as f32,
    ];
    // a reply and a turn end with their choice's numbers, whole and below 2^22
    let choice = match command {
        Command::Reply { choice, .. } | Command::Turn { choice, .. } => {
            choice.to_numbers().to_vec()
        }
        _ => Vec::new(),
    };
    Ok((
        header,
        ids.iter()
            .chain(stop)
            .chain(&choice)
            .map(|&t| t as f32)
            .collect(),
    ))
}

/// How many numbers of a choice a command of `op` carries after its ids and stops.
fn choice_numbers(op: usize) -> usize {
    if op == 2 || op == 12 { 6 } else { 0 }
}

fn whole(value: f32) -> Result<usize> {
    if value >= 0. && value <= MOST as f32 && value.fract() == 0. {
        Ok(value as usize)
    } else {
        Err(EngineError::InvalidConfig(
            "a command that is not whole numbers",
        ))
    }
}

/// Hands the first node's command to every node over the ring: the first node passes `Some`, the others `None`, and all return the command. A butterfly sum in float32 of the first node's numbers and everyone else's zeros
/// gives every node the numbers exactly (they are whole numbers float32 holds).
pub fn share_command<E: Exchange>(
    me: usize,
    nodes: usize,
    command: Option<&Command>,
    link: &mut E,
) -> Result<Command> {
    let (mut header, body) = match command {
        Some(command) if me == 0 => encode(command)?,
        None if me != 0 => ([0.; 5], Vec::new()),
        _ => {
            return Err(EngineError::InvalidConfig(
                "the first node, and only it, gives the command",
            ));
        }
    };
    butterfly_sum(me, nodes, &mut header, link)?;
    let (op, n_ids, max_new, n_stop, argument) = (
        whole(header[0])?,
        whole(header[1])?,
        whole(header[2])?,
        whole(header[3])?,
        whole(header[4])?,
    );
    let mut numbers = if me == 0 {
        body
    } else {
        vec![0.; n_ids + n_stop + choice_numbers(op)]
    };
    if !numbers.is_empty() {
        butterfly_sum(me, nodes, &mut numbers, link)?;
    }
    let all: Vec<u32> = numbers
        .into_iter()
        .map(|v| whole(v).map(|v| v as u32))
        .collect::<Result<_>>()?;
    let (ids, rest) = all.split_at(n_ids);
    let (stop, rest) = rest.split_at(n_stop);
    let choice = || -> Result<Choice> {
        let numbers: [u32; 6] = rest
            .try_into()
            .map_err(|_| EngineError::InvalidConfig("a command cut short"))?;
        Choice::from_numbers(numbers).ok_or(EngineError::InvalidConfig(
            "a choice of the next token out of its range",
        ))
    };
    Ok(match op {
        0 => Command::Idle,
        1 => Command::Read { ids: ids.to_vec() },
        2 => Command::Reply {
            ids: ids.to_vec(),
            max_new,
            stop: stop.to_vec(),
            choice: choice()?,
        },
        3 => Command::Mark,
        4 => Command::Back { mark: argument },
        5 => Command::Reset,
        6 => Command::Quit,
        9 => Command::Switch {
            conversation: argument,
        },
        10 => Command::Close {
            conversation: argument,
        },
        11 => {
            let (mut appends, mut rest) = (Vec::with_capacity(argument), ids);
            for _ in 0..argument {
                let [k, n, tail @ ..] = rest else {
                    return Err(EngineError::InvalidConfig("a command cut short"));
                };
                let n = *n as usize;
                if n > tail.len() {
                    return Err(EngineError::InvalidConfig("a command cut short"));
                }
                appends.push((*k as usize, tail[..n].to_vec()));
                rest = &tail[n..];
            }
            Command::Together {
                appends,
                max_new,
                stop: stop.to_vec(),
            }
        }
        12 => Command::Turn {
            conversation: argument,
            ids: ids.to_vec(),
            max_new,
            stop: stop.to_vec(),
            choice: choice()?,
        },
        13 => Command::Step {
            read: argument != 0,
        },
        7 | 8 => {
            let name = ids
                .iter()
                .map(|&b| {
                    u8::try_from(b)
                        .map_err(|_| EngineError::InvalidConfig("a name that is not bytes"))
                })
                .collect::<Result<Vec<u8>>>()?;
            if op == 7 {
                Command::Save { name }
            } else {
                Command::Load { name }
            }
        }
        _ => return Err(EngineError::InvalidConfig("an unknown command")),
    })
}

#[cfg(test)]
mod guess_tests {
    use super::*;
    use crate::nemotron_ring::channel_links;

    /// A node that writes a cycle: what it reads is all its state, so a right guess is easy to make and every slip of the bookkeeping shows.
    #[derive(Default)]
    struct Cycle(Vec<u32>);

    fn after(token: u32) -> u32 {
        (token + 1) % 6
    }

    impl RingSequence for Cycle {
        type Saved = usize;
        fn read_tokens<E: Exchange>(
            &mut self,
            ids: &[u32],
            _link: &mut E,
            _wire: Wire,
        ) -> Result<()> {
            self.0.extend_from_slice(ids);
            Ok(())
        }
        fn token_after_all<E: Exchange>(
            &mut self,
            ids: &[u32],
            _link: &mut E,
            _wire: Wire,
        ) -> Result<u32> {
            self.0.extend_from_slice(ids);
            Ok(after(ids[ids.len() - 1]))
        }
        fn token_after_one<E: Exchange>(
            &mut self,
            id: u32,
            _link: &mut E,
            _wire: Wire,
        ) -> Result<u32> {
            self.0.push(id);
            Ok(after(id))
        }
        fn token_after_guess<E: Exchange>(
            &mut self,
            id: u32,
            guess: u32,
            _link: &mut E,
            _wire: Wire,
        ) -> Result<(u32, Option<u32>)> {
            self.0.push(id);
            if guess != after(id) {
                return Ok((after(id), None));
            }
            self.0.push(guess);
            Ok((after(id), Some(after(guess))))
        }
        fn save_point(&mut self) -> usize {
            self.0.len()
        }
        fn go_back(&mut self, to: &usize) -> Result<()> {
            self.0.truncate(*to);
            Ok(())
        }
        fn start_over(&mut self) {
            self.0.clear();
        }
    }

    #[test]
    fn right_guesses_write_the_same_tokens_and_read_the_same_text() {
        for stop in [vec![], vec![4], vec![0, 3]] {
            for max_new in 1..=15 {
                let run = |guessing: bool| {
                    let (mut node, mut talk, mut link) = (
                        Cycle::default(),
                        Conversation::<Cycle>::new(4),
                        channel_links(1).pop().unwrap(),
                    );
                    talk.set_guessing(guessing);
                    let mut log = Vec::new();
                    let say = |talk: &mut Conversation<Cycle>,
                               node: &mut Cycle,
                               link: &mut crate::nemotron_ring::ChannelLinks,
                               ids: &[u32],
                               max: usize| {
                        let mut out = Vec::new();
                        let reply = talk
                            .reply(node, ids, max, &stop, link, Wire::F32, &mut |t| out.push(t))
                            .unwrap();
                        (out, reply, talk.pending(), node.0.clone())
                    };
                    log.push(say(
                        &mut talk,
                        &mut node,
                        &mut link,
                        &[0, 1, 2, 3, 4, 5, 0, 1],
                        max_new,
                    ));
                    let mark = talk.mark(&mut node);
                    log.push(say(&mut talk, &mut node, &mut link, &[], 7));
                    talk.back(&mut node, mark).unwrap();
                    log.push(say(&mut talk, &mut node, &mut link, &[2], max_new + 3));
                    talk.reset(&mut node);
                    log.push(say(&mut talk, &mut node, &mut link, &[3, 4], max_new));
                    (log, talk.guesses())
                };
                let (plain, guessed) = (run(false), run(true));
                assert!(
                    plain.0 == guessed.0,
                    "max {max_new}, stop {stop:?}:\n{:?}\n{:?}",
                    plain.0,
                    guessed.0
                );
                if stop.is_empty() && max_new >= 3 {
                    // an added token that breaks the cycle may cost a wrong guess
                    assert!(
                        guessed.1.1 > 0 && guessed.1.0 - guessed.1.1 <= 2,
                        "max {max_new}: {:?} guesses on a cycle",
                        guessed.1
                    );
                }
            }
        }
    }
}
