//! Bounded protocol v2 for model-aware loopback expert execution.
//! Peer IDs are ephemeral identifiers, not authenticated identities.
#[cfg(test)]
mod codec_tests;
use std::io::{self, Read, Write};
pub const VERSION: u16 = 2;
pub const MAX_ELEMENTS: usize = 65_536;
/// Most expert ids a model can number. The ids of a layered model are flat (`layer * experts + expert`): Qwen3-30B-A3B has 48 x 128 = 6,144 of them, OLMoE 16 x 64.
/// It was 4096, which an owner of Qwen3 refused at its first advertisement (ADR 0098). An advertisement of 8192 ids is 32 KiB, far inside `MAX_FRAME`.
pub const MAX_EXPERTS: usize = 8192;
pub const MAX_BATCH_EXPERTS: usize = 16;
/// Most tokens one `ExecuteTokens` or `ProjectRowsTokens` request carries (the sessions of a batch).
pub const MAX_BATCH_TOKENS: usize = 16;
/// Most groups (an expert and the tokens that chose it) one `ExecuteGroups` request carries (ADR 0100).
pub const MAX_GROUPS: usize = 16;
pub const MAX_FRAME: usize = 15 + 64 + 16 + MAX_ELEMENTS * 4;
pub type Identity = [u8; 32];
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Advertisement {
    pub peer_id: Identity,
    pub model_id: Identity,
    pub input_size: u32,
    pub hidden_size: u32,
    pub total_experts: u32,
    pub top_k: u32,
    pub experts: Vec<u32>,
    /// Decoded-payload bytes the peer admits for experts, which a coordinator can plan a placement with
    /// (ADR 0071). A claim by the peer, enforced by its own residency admission, not a verified fact. `None`
    /// states nothing and leaves the frame as it was before the field existed.
    pub memory_budget_bytes: Option<u64>,
}
impl Advertisement {
    pub fn validate(&self) -> io::Result<()> {
        if self.input_size == 0
            || self.input_size as usize > MAX_ELEMENTS
            || self.hidden_size == 0
            || self.hidden_size as usize > MAX_ELEMENTS
            || self.total_experts == 0
            || self.total_experts as usize > MAX_EXPERTS
            || self.top_k == 0
            || self.top_k > self.total_experts
            || self.experts.len() > self.total_experts as usize
            || self.experts.iter().any(|id| *id >= self.total_experts)
            || self.experts.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(invalid("invalid expert advertisement"));
        }
        Ok(())
    }
}
#[derive(Debug, PartialEq)]
pub enum Message {
    /// Opt-in v2 extension. Replies preserve requested expert order, flattened.
    ExecuteBatch {
        request_id: u64,
        peer_id: Identity,
        model_id: Identity,
        experts: Vec<u32>,
        input: Vec<f32>,
    },
    BatchOutput {
        request_id: u64,
        output: Vec<f32>,
    },
    Execute {
        request_id: u64,
        peer_id: Identity,
        model_id: Identity,
        expert: u32,
        input: Vec<f32>,
    },
    /// Opt-in extension: the rows of dense matrix `matrix` that the peer holds, multiplied by
    /// `input`. The reply is `Output` with one value per row held, in row order.
    ProjectRows {
        request_id: u64,
        peer_id: Identity,
        model_id: Identity,
        matrix: u32,
        input: Vec<f32>,
    },
    /// Opt-in extension (ADR 0072): one expert over `tokens` inputs laid out one after the other in `input`
    /// (`tokens` rows of the input width). The reply is `Output` with `tokens` rows of the output width, in order.
    ExecuteTokens {
        request_id: u64,
        peer_id: Identity,
        model_id: Identity,
        expert: u32,
        tokens: u32,
        input: Vec<f32>,
    },
    /// Opt-in extension (ADR 0072): `ProjectRows` for `tokens` inputs laid out one after the other. The reply is
    /// `Output` with, for each token in order, one value per row held.
    ProjectRowsTokens {
        request_id: u64,
        peer_id: Identity,
        model_id: Identity,
        matrix: u32,
        tokens: u32,
        input: Vec<f32>,
    },
    /// Opt-in extension (ADR 0100): the attention of layer `layer` for the query heads this peer holds, for `tokens` rows of the layer-normalized input laid out one
    /// after the other, on the K/V cache that the peer keeps for `session`. `start` is the length the sender believes the cache has: the peer takes the cache back
    /// to `start` positions first (a pass whose tokens were not accepted), and refuses a `start` beyond what it holds. The reply is `Output` with `tokens` rows of
    /// the hidden width, the part of the layer's output that these heads give; the parts of all the peers added up are the output of the layer.
    AttendTokens {
        request_id: u64,
        peer_id: Identity,
        model_id: Identity,
        session: u64,
        layer: u32,
        start: u32,
        tokens: u32,
        input: Vec<f32>,
    },
    /// Opt-in extension (ADR 0100): the peer forgets the K/V caches it keeps for `session`. The reply is `Pong`.
    AttendEnd {
        request_id: u64,
        peer_id: Identity,
        model_id: Identity,
        session: u64,
    },
    /// Opt-in extension (ADR 0100): the experts of one layer that this peer holds for a pass, each over the tokens that chose it, in one request. Group `i` is expert
    /// `experts[i]` over `tokens[i]` inputs; the rows of all the groups are laid out one after the other in `input`, group after group. The peer may run the groups side by side.
    /// The reply is `Output` with the rows of the results (the input width, as `ExecuteTokens` gives) in the same order.
    ExecuteGroups {
        request_id: u64,
        peer_id: Identity,
        model_id: Identity,
        experts: Vec<u32>,
        tokens: Vec<u32>,
        input: Vec<f32>,
    },
    Output {
        request_id: u64,
        output: Vec<f32>,
    },
    Failure {
        request_id: u64,
        code: u32,
    },
    Ping {
        request_id: u64,
    },
    Pong {
        request_id: u64,
    },
    Describe {
        request_id: u64,
    },
    Advertise {
        request_id: u64,
        advertisement: Advertisement,
    },
}
impl Message {
    pub fn request_id(&self) -> u64 {
        match self {
            Self::Execute { request_id, .. }
            | Self::ExecuteTokens { request_id, .. }
            | Self::ProjectRowsTokens { request_id, .. }
            | Self::AttendTokens { request_id, .. }
            | Self::AttendEnd { request_id, .. }
            | Self::ExecuteGroups { request_id, .. }
            | Self::ProjectRows { request_id, .. }
            | Self::ExecuteBatch { request_id, .. }
            | Self::BatchOutput { request_id, .. }
            | Self::Output { request_id, .. }
            | Self::Failure { request_id, .. }
            | Self::Ping { request_id }
            | Self::Pong { request_id }
            | Self::Describe { request_id }
            | Self::Advertise { request_id, .. } => *request_id,
        }
    }
}
fn invalid(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
/// `tokens` inputs laid out one after the other: one to `MAX_BATCH_TOKENS` of them, the rows of equal length.
pub fn validate_tokens(tokens: u32, input_len: usize) -> io::Result<()> {
    let tokens = tokens as usize;
    if !(1..=MAX_BATCH_TOKENS).contains(&tokens)
        || input_len == 0
        || !input_len.is_multiple_of(tokens)
    {
        return Err(invalid("invalid token rows"));
    }
    Ok(())
}
/// The groups of an `ExecuteGroups` (ADR 0100): one to `MAX_GROUPS`, each of an expert that is not in another group and of one to `MAX_BATCH_TOKENS` tokens, with the rows of all of them laid out
/// in `input_len` values, a whole number of values for each token and the frame (the table of the groups included) inside `MAX_FRAME`.
pub fn validate_groups(experts: &[u32], tokens: &[u32], input_len: usize) -> io::Result<()> {
    if experts.is_empty()
        || experts.len() > MAX_GROUPS
        || experts.len() != tokens.len()
        || tokens
            .iter()
            .any(|t| !(1..=MAX_BATCH_TOKENS as u32).contains(t))
        || experts.iter().any(|id| *id as usize >= MAX_EXPERTS)
        || experts
            .iter()
            .enumerate()
            .any(|(i, id)| experts[..i].contains(id))
    {
        return Err(invalid("invalid expert groups"));
    }
    let total: usize = tokens.iter().map(|t| *t as usize).sum();
    if input_len == 0
        || input_len + 2 * experts.len() > MAX_ELEMENTS
        || !input_len.is_multiple_of(total)
    {
        return Err(invalid("invalid expert groups"));
    }
    Ok(())
}
/// Bound total returned floats before any expert work or output allocation.
pub fn validate_batch(experts: &[u32], input_len: usize) -> io::Result<()> {
    if !(2..=MAX_BATCH_EXPERTS).contains(&experts.len())
        || input_len == 0
        || input_len
            .checked_mul(experts.len())
            .is_none_or(|n| n > MAX_ELEMENTS)
        || experts.iter().any(|id| *id as usize >= MAX_EXPERTS)
        || experts
            .iter()
            .enumerate()
            .any(|(i, id)| experts[..i].contains(id))
    {
        return Err(invalid("invalid expert batch"));
    }
    Ok(())
}
fn vector_bytes(v: &[f32]) -> io::Result<usize> {
    if v.is_empty() || v.len() > MAX_ELEMENTS || v.iter().any(|x| !x.is_finite()) {
        return Err(invalid("invalid tensor"));
    }
    Ok(4 + v.len() * 4)
}
fn push_vector(bytes: &mut Vec<u8>, v: &[f32]) {
    bytes.extend_from_slice(&(v.len() as u32).to_be_bytes());
    // The words are written in place: one resize, then a straight loop (the same big-endian bytes as pushing them one by one).
    let start = bytes.len();
    bytes.resize(start + v.len() * 4, 0);
    let (words, _) = bytes[start..].as_chunks_mut::<4>();
    for (word, x) in words.iter_mut().zip(v) {
        *word = x.to_bits().to_be_bytes();
    }
}
pub fn encode(message: &Message) -> io::Result<Vec<u8>> {
    let mut frame = Vec::new();
    encode_into(message, &mut frame)?;
    Ok(frame)
}
/// Same v2 wire bytes, one bounded caller-owned frame. Empty on error.
/// Capacity is retained; buffers contain activations and are not securely erased.
pub fn encode_into(message: &Message, body: &mut Vec<u8>) -> io::Result<()> {
    body.clear();
    let payload = match message {
        Message::Execute { input, .. } | Message::ProjectRows { input, .. } => {
            68 + vector_bytes(input)?
        }
        Message::ExecuteTokens { tokens, input, .. }
        | Message::ProjectRowsTokens { tokens, input, .. } => {
            validate_tokens(*tokens, input.len())?;
            72 + vector_bytes(input)?
        }
        Message::Output { output, .. } | Message::BatchOutput { output, .. } => {
            vector_bytes(output)?
        }
        Message::ExecuteBatch { experts, input, .. } => {
            validate_batch(experts, input.len())?;
            68 + experts.len() * 4 + vector_bytes(input)?
        }
        Message::AttendTokens { tokens, input, .. } => {
            validate_tokens(*tokens, input.len())?;
            84 + vector_bytes(input)?
        }
        Message::AttendEnd { .. } => 72,
        Message::ExecuteGroups {
            experts,
            tokens,
            input,
            ..
        } => {
            validate_groups(experts, tokens, input.len())?;
            68 + experts.len() * 8 + vector_bytes(input)?
        }
        Message::Failure { .. } => 4,
        Message::Advertise {
            advertisement: a, ..
        } => {
            a.validate()?;
            84 + a.experts.len() * 4 + 8 * usize::from(a.memory_budget_bytes.is_some())
        }
        Message::Ping { .. } | Message::Pong { .. } | Message::Describe { .. } => 0,
    };
    let len = 15 + payload;
    if len > MAX_FRAME {
        return Err(invalid("frame exceeds limit"));
    }
    body.try_reserve_exact(len + 4)
        .map_err(|_| io::Error::other("frame allocation failed"))?;
    body.extend_from_slice(&(len as u32).to_be_bytes());
    body.extend_from_slice(b"MMOE");
    body.extend_from_slice(&VERSION.to_be_bytes());
    body.push(match message {
        Message::Execute { .. } => 1,
        Message::Output { .. } => 2,
        Message::Failure { .. } => 3,
        Message::Ping { .. } => 4,
        Message::Pong { .. } => 5,
        Message::Describe { .. } => 6,
        Message::Advertise { .. } => 7,
        Message::ExecuteBatch { .. } => 8,
        Message::BatchOutput { .. } => 9,
        Message::ProjectRows { .. } => 10,
        Message::ExecuteTokens { .. } => 11,
        Message::ProjectRowsTokens { .. } => 12,
        Message::AttendTokens { .. } => 13,
        Message::AttendEnd { .. } => 14,
        Message::ExecuteGroups { .. } => 15,
    });
    body.extend_from_slice(&message.request_id().to_be_bytes());
    match message {
        Message::ExecuteBatch {
            peer_id,
            model_id,
            experts,
            input,
            ..
        } => {
            body.extend_from_slice(peer_id);
            body.extend_from_slice(model_id);
            body.extend_from_slice(&(experts.len() as u32).to_be_bytes());
            for id in experts {
                body.extend_from_slice(&id.to_be_bytes());
            }
            push_vector(body, input);
        }
        Message::BatchOutput { output, .. } => push_vector(body, output),
        Message::Execute {
            peer_id,
            model_id,
            expert,
            input,
            ..
        } => {
            body.extend_from_slice(peer_id);
            body.extend_from_slice(model_id);
            body.extend_from_slice(&expert.to_be_bytes());
            push_vector(body, input);
        }
        Message::ProjectRows {
            peer_id,
            model_id,
            matrix,
            input,
            ..
        } => {
            body.extend_from_slice(peer_id);
            body.extend_from_slice(model_id);
            body.extend_from_slice(&matrix.to_be_bytes());
            push_vector(body, input);
        }
        Message::ExecuteTokens {
            peer_id,
            model_id,
            expert: first,
            tokens,
            input,
            ..
        }
        | Message::ProjectRowsTokens {
            peer_id,
            model_id,
            matrix: first,
            tokens,
            input,
            ..
        } => {
            body.extend_from_slice(peer_id);
            body.extend_from_slice(model_id);
            body.extend_from_slice(&first.to_be_bytes());
            body.extend_from_slice(&tokens.to_be_bytes());
            push_vector(body, input);
        }
        Message::AttendTokens {
            peer_id,
            model_id,
            session,
            layer,
            start,
            tokens,
            input,
            ..
        } => {
            body.extend_from_slice(peer_id);
            body.extend_from_slice(model_id);
            body.extend_from_slice(&session.to_be_bytes());
            body.extend_from_slice(&layer.to_be_bytes());
            body.extend_from_slice(&start.to_be_bytes());
            body.extend_from_slice(&tokens.to_be_bytes());
            push_vector(body, input);
        }
        Message::AttendEnd {
            peer_id,
            model_id,
            session,
            ..
        } => {
            body.extend_from_slice(peer_id);
            body.extend_from_slice(model_id);
            body.extend_from_slice(&session.to_be_bytes());
        }
        Message::ExecuteGroups {
            peer_id,
            model_id,
            experts,
            tokens,
            input,
            ..
        } => {
            body.extend_from_slice(peer_id);
            body.extend_from_slice(model_id);
            body.extend_from_slice(&(experts.len() as u32).to_be_bytes());
            for (id, count) in experts.iter().zip(tokens) {
                body.extend_from_slice(&id.to_be_bytes());
                body.extend_from_slice(&count.to_be_bytes());
            }
            push_vector(body, input);
        }
        Message::Output { output, .. } => push_vector(body, output),
        Message::Failure { code, .. } => body.extend_from_slice(&code.to_be_bytes()),
        Message::Advertise {
            advertisement: a, ..
        } => {
            body.extend_from_slice(&a.peer_id);
            body.extend_from_slice(&a.model_id);
            for value in [
                a.input_size,
                a.hidden_size,
                a.total_experts,
                a.top_k,
                a.experts.len() as u32,
            ] {
                body.extend_from_slice(&value.to_be_bytes());
            }
            for id in &a.experts {
                body.extend_from_slice(&id.to_be_bytes());
            }
            if let Some(bytes) = a.memory_budget_bytes {
                body.extend_from_slice(&bytes.to_be_bytes());
            }
        }
        Message::Ping { .. } | Message::Pong { .. } | Message::Describe { .. } => {}
    }
    debug_assert_eq!(body.len(), len + 4);
    Ok(())
}
struct Decoder<'a> {
    bytes: &'a [u8],
    offset: usize,
}
impl Decoder<'_> {
    fn take<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let end = self
            .offset
            .checked_add(N)
            .ok_or_else(|| invalid("overflow"))?;
        let bytes = self
            .bytes
            .get(self.offset..end)
            .ok_or_else(|| invalid("truncated"))?;
        self.offset = end;
        bytes.try_into().map_err(|_| invalid("truncated"))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_be_bytes(self.take()?))
    }
    fn vector(&mut self) -> io::Result<Vec<f32>> {
        let len = self.u32()? as usize;
        if len == 0 || len > MAX_ELEMENTS || self.bytes.len() - self.offset != len * 4 {
            return Err(invalid("invalid tensor length"));
        }
        // The length was checked against the bytes left: the words are read in a straight loop and finiteness is tested in a second pass (the same refusal).
        let words = &self.bytes[self.offset..self.offset + len * 4];
        let (words, _) = words.as_chunks::<4>();
        let v: Vec<f32> = words
            .iter()
            .map(|w| f32::from_bits(u32::from_be_bytes(*w)))
            .collect();
        self.offset += len * 4;
        if !v.iter().all(|x| x.is_finite()) {
            return Err(invalid("nonfinite tensor"));
        }
        Ok(v)
    }
    fn advertisement(&mut self) -> io::Result<Advertisement> {
        let peer_id = self.take()?;
        let model_id = self.take()?;
        let input_size = self.u32()?;
        let hidden_size = self.u32()?;
        let total_experts = self.u32()?;
        let top_k = self.u32()?;
        let len = self.u32()? as usize;
        // The expert IDs, then optionally the 8 bytes of the memory budget and nothing else.
        let remaining = self.bytes.len() - self.offset;
        if len > MAX_EXPERTS || (remaining != len * 4 && remaining != len * 4 + 8) {
            return Err(invalid("invalid advertisement length"));
        }
        let mut experts = Vec::with_capacity(len);
        for _ in 0..len {
            experts.push(self.u32()?);
        }
        let memory_budget_bytes = if remaining == len * 4 {
            None
        } else {
            Some(u64::from_be_bytes(self.take()?))
        };
        let a = Advertisement {
            peer_id,
            model_id,
            input_size,
            hidden_size,
            total_experts,
            top_k,
            experts,
            memory_budget_bytes,
        };
        a.validate()?;
        Ok(a)
    }
}
pub fn decode(body: &[u8]) -> io::Result<Message> {
    if !(15..=MAX_FRAME).contains(&body.len()) {
        return Err(invalid("invalid frame length"));
    }
    let mut d = Decoder {
        bytes: body,
        offset: 0,
    };
    if d.take::<4>()? != *b"MMOE" || u16::from_be_bytes(d.take()?) != VERSION {
        return Err(invalid("unsupported protocol"));
    }
    let op = d.take::<1>()?[0];
    let request_id = u64::from_be_bytes(d.take()?);
    let message = match op {
        1 => Message::Execute {
            request_id,
            peer_id: d.take()?,
            model_id: d.take()?,
            expert: d.u32()?,
            input: d.vector()?,
        },
        2 => Message::Output {
            request_id,
            output: d.vector()?,
        },
        3 => Message::Failure {
            request_id,
            code: d.u32()?,
        },
        4 => Message::Ping { request_id },
        5 => Message::Pong { request_id },
        6 => Message::Describe { request_id },
        7 => Message::Advertise {
            request_id,
            advertisement: d.advertisement()?,
        },
        8 => {
            let peer_id = d.take()?;
            let model_id = d.take()?;
            let count = d.u32()? as usize;
            if !(2..=MAX_BATCH_EXPERTS).contains(&count) {
                return Err(invalid("invalid batch count"));
            }
            let mut experts = Vec::with_capacity(count);
            for _ in 0..count {
                experts.push(d.u32()?);
            }
            let input = d.vector()?;
            validate_batch(&experts, input.len())?;
            Message::ExecuteBatch {
                request_id,
                peer_id,
                model_id,
                experts,
                input,
            }
        }
        9 => Message::BatchOutput {
            request_id,
            output: d.vector()?,
        },
        10 => Message::ProjectRows {
            request_id,
            peer_id: d.take()?,
            model_id: d.take()?,
            matrix: d.u32()?,
            input: d.vector()?,
        },
        11 | 12 => {
            let peer_id = d.take()?;
            let model_id = d.take()?;
            let first = d.u32()?;
            let tokens = d.u32()?;
            let input = d.vector()?;
            validate_tokens(tokens, input.len())?;
            if op == 11 {
                Message::ExecuteTokens {
                    request_id,
                    peer_id,
                    model_id,
                    expert: first,
                    tokens,
                    input,
                }
            } else {
                Message::ProjectRowsTokens {
                    request_id,
                    peer_id,
                    model_id,
                    matrix: first,
                    tokens,
                    input,
                }
            }
        }
        13 => {
            let peer_id = d.take()?;
            let model_id = d.take()?;
            let session = u64::from_be_bytes(d.take()?);
            let layer = d.u32()?;
            let start = d.u32()?;
            let tokens = d.u32()?;
            let input = d.vector()?;
            validate_tokens(tokens, input.len())?;
            Message::AttendTokens {
                request_id,
                peer_id,
                model_id,
                session,
                layer,
                start,
                tokens,
                input,
            }
        }
        14 => Message::AttendEnd {
            request_id,
            peer_id: d.take()?,
            model_id: d.take()?,
            session: u64::from_be_bytes(d.take()?),
        },
        15 => {
            let peer_id = d.take()?;
            let model_id = d.take()?;
            let count = d.u32()? as usize;
            if !(1..=MAX_GROUPS).contains(&count) {
                return Err(invalid("invalid group count"));
            }
            let (mut experts, mut tokens) = (Vec::with_capacity(count), Vec::with_capacity(count));
            for _ in 0..count {
                experts.push(d.u32()?);
                tokens.push(d.u32()?);
            }
            let input = d.vector()?;
            validate_groups(&experts, &tokens, input.len())?;
            Message::ExecuteGroups {
                request_id,
                peer_id,
                model_id,
                experts,
                tokens,
                input,
            }
        }
        _ => return Err(invalid("unknown operation")),
    };
    if d.offset != body.len() {
        return Err(invalid("trailing bytes"));
    }
    Ok(message)
}
pub fn read_message(reader: &mut impl Read) -> io::Result<Message> {
    read_next_message(reader)?
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "missing frame"))
}
/// Clean EOF between frames ends a session; EOF inside a frame is an error.
pub fn read_next_message(reader: &mut impl Read) -> io::Result<Option<Message>> {
    read_next_message_buffered(reader, &mut Vec::new())
}
/// Reuse only the bounded wire-body buffer; decoded tensors retain owned storage.
/// On I/O/decode errors the session must close, never replay a partial frame.
pub fn read_next_message_buffered(
    reader: &mut impl Read,
    body: &mut Vec<u8>,
) -> io::Result<Option<Message>> {
    body.clear();
    let mut length = [0; 4];
    loop {
        match reader.read(&mut length[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    reader.read_exact(&mut length[1..])?;
    let length = u32::from_be_bytes(length) as usize;
    if !(15..=MAX_FRAME).contains(&length) {
        return Err(invalid("invalid frame length"));
    }
    body.try_reserve_exact(length)
        .map_err(|_| io::Error::other("frame allocation failed"))?;
    body.resize(length, 0);
    reader.read_exact(body)?;
    decode(body).map(Some)
}
pub fn write_message(writer: &mut impl Write, message: &Message) -> io::Result<()> {
    writer.write_all(&encode(message)?)
}
pub fn write_message_buffered(
    writer: &mut impl Write,
    message: &Message,
    frame: &mut Vec<u8>,
) -> io::Result<()> {
    encode_into(message, frame)?;
    writer.write_all(frame)
}
#[cfg(test)]
mod tests {
    #[test]
    fn session_eof_and_consecutive_frames() {
        use super::*;
        assert!(read_next_message(&mut &[][..]).unwrap().is_none());
        for truncated in [&[0_u8][..], &[0, 0, 0][..], &[0, 0, 0, 15, 2][..]] {
            assert_eq!(
                read_next_message(&mut &*truncated).unwrap_err().kind(),
                io::ErrorKind::UnexpectedEof
            );
        }
        let mut bytes = Vec::new();
        write_message(&mut bytes, &Message::Ping { request_id: 1 }).unwrap();
        write_message(&mut bytes, &Message::Ping { request_id: 2 }).unwrap();
        let mut reader = bytes.as_slice();
        assert_eq!(
            read_next_message(&mut reader).unwrap(),
            Some(Message::Ping { request_id: 1 })
        );
        assert_eq!(
            read_next_message(&mut reader).unwrap(),
            Some(Message::Ping { request_id: 2 })
        );
        assert_eq!(read_next_message(&mut reader).unwrap(), None);
    }
    use super::*;
    fn advert() -> Advertisement {
        Advertisement {
            peer_id: [1; 32],
            model_id: [2; 32],
            input_size: 3,
            hidden_size: 8,
            total_experts: 4,
            top_k: 2,
            experts: vec![0, 2],
            memory_budget_bytes: None,
        }
    }
    #[test]
    fn round_trips() {
        for message in [
            Message::Execute {
                request_id: 42,
                peer_id: [1; 32],
                model_id: [2; 32],
                expert: 3,
                input: vec![1., -2., 0.],
            },
            Message::Output {
                request_id: 42,
                output: vec![1.],
            },
            Message::Failure {
                request_id: 42,
                code: 2,
            },
            Message::Ping { request_id: 43 },
            Message::Pong { request_id: 43 },
            Message::Describe { request_id: 44 },
            Message::Advertise {
                request_id: 44,
                advertisement: advert(),
            },
        ] {
            assert_eq!(
                read_message(&mut encode(&message).unwrap().as_slice()).unwrap(),
                message
            );
        }
    }
    #[test]
    fn rejects_oversized_prefix_before_reading_body() {
        assert!(read_message(&mut u32::MAX.to_be_bytes().as_slice()).is_err());
    }
    #[test]
    fn rejects_invalid_vectors() {
        for v in [
            vec![],
            vec![f32::NAN],
            vec![f32::INFINITY],
            vec![0.; MAX_ELEMENTS + 1],
        ] {
            assert!(
                encode(&Message::Output {
                    request_id: 1,
                    output: v
                })
                .is_err()
            );
        }
    }
    #[test]
    fn rejects_malformed_frames() {
        for msg in [
            Message::Output {
                request_id: 1,
                output: vec![1.],
            },
            Message::Advertise {
                request_id: 2,
                advertisement: advert(),
            },
        ] {
            let original = encode(&msg).unwrap();
            for end in 0..original.len() {
                assert!(read_message(&mut &original[..end]).is_err());
            }
            for offset in [4, 9, 10] {
                let mut bad = original.clone();
                bad[offset] = 255;
                assert!(read_message(&mut bad.as_slice()).is_err());
            }
            let mut body = original[4..].to_vec();
            body.push(0);
            assert!(decode(&body).is_err());
        }
        let mut bad = encode(&Message::Output {
            request_id: 1,
            output: vec![1.],
        })
        .unwrap();
        let len = bad.len();
        bad[len - 4..].copy_from_slice(&f32::NAN.to_bits().to_be_bytes());
        assert!(read_message(&mut bad.as_slice()).is_err());
    }
    #[test]
    fn rejects_invalid_advertisements() {
        for ids in [vec![0, 0], vec![2, 1], vec![4], vec![0; MAX_EXPERTS + 1]] {
            let a = Advertisement {
                experts: ids,
                ..advert()
            };
            assert!(
                encode(&Message::Advertise {
                    request_id: 1,
                    advertisement: a
                })
                .is_err()
            );
        }
        let mut bytes = encode(&Message::Advertise {
            request_id: 1,
            advertisement: advert(),
        })
        .unwrap();
        // Header15 + peer/model IDs64 + four dimensions16, then expert count.
        bytes[4 + 95..4 + 99].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(read_message(&mut bytes.as_slice()).is_err());
        let mut a = advert();
        a.input_size = 0;
        assert!(a.validate().is_err());
        let mut a = advert();
        a.experts.clear();
        assert!(a.validate().is_ok());
    }
    #[test]
    fn token_rows_round_trip_and_are_bounded() {
        for tokens in [1u32, 2, 5, MAX_BATCH_TOKENS as u32] {
            let input: Vec<f32> = (0..tokens as usize * 6).map(|i| i as f32 / 7.).collect();
            for message in [
                Message::ExecuteTokens {
                    request_id: 11,
                    peer_id: [3; 32],
                    model_id: [4; 32],
                    expert: 1023,
                    tokens,
                    input: input.clone(),
                },
                Message::ProjectRowsTokens {
                    request_id: 12,
                    peer_id: [3; 32],
                    model_id: [4; 32],
                    matrix: 0,
                    tokens,
                    input,
                },
            ] {
                let frame = encode(&message).unwrap();
                assert_eq!(read_message(&mut frame.as_slice()).unwrap(), message);
                let mut again = Vec::new();
                encode_into(&message, &mut again).unwrap();
                assert_eq!(again, frame);
            }
        }
        // Zero tokens, too many, rows of unequal length, and an empty vector are refused on both sides.
        for (tokens, len) in [
            (0u32, 6usize),
            (MAX_BATCH_TOKENS as u32 + 1, 34),
            (4, 6),
            (3, 7),
        ] {
            let message = Message::ExecuteTokens {
                request_id: 1,
                peer_id: [3; 32],
                model_id: [4; 32],
                expert: 0,
                tokens,
                input: vec![0.5; len],
            };
            assert!(encode(&message).is_err(), "{tokens} {len}");
        }
        let good = Message::ProjectRowsTokens {
            request_id: 1,
            peer_id: [3; 32],
            model_id: [4; 32],
            matrix: 0,
            tokens: 2,
            input: vec![0.5; 8],
        };
        let mut frame = encode(&good).unwrap();
        // Header 15 + peer/model 64 + matrix 4, then the token count: make it 3, which does not divide 8.
        frame[4 + 83..4 + 87].copy_from_slice(&3u32.to_be_bytes());
        assert!(read_message(&mut frame.as_slice()).is_err());
        frame[4 + 83..4 + 87].copy_from_slice(&0u32.to_be_bytes());
        assert!(read_message(&mut frame.as_slice()).is_err());
        // The biggest request is still a frame.
        let widest = Message::ExecuteTokens {
            request_id: 1,
            peer_id: [3; 32],
            model_id: [4; 32],
            expert: 0,
            tokens: 16,
            input: vec![0.25; MAX_ELEMENTS],
        };
        let frame = encode(&widest).unwrap();
        assert!(frame.len() - 4 <= MAX_FRAME);
        assert_eq!(read_message(&mut frame.as_slice()).unwrap(), widest);
    }
    #[test]
    fn the_memory_budget_is_optional_and_exact() {
        let plain = encode(&Message::Advertise {
            request_id: 1,
            advertisement: advert(),
        })
        .unwrap();
        for budget in [0, 1, 3 << 30, u64::MAX] {
            let a = Advertisement {
                memory_budget_bytes: Some(budget),
                ..advert()
            };
            let frame = encode(&Message::Advertise {
                request_id: 1,
                advertisement: a.clone(),
            })
            .unwrap();
            // Eight bytes longer than the frame without the field, which is unchanged.
            assert_eq!(frame.len(), plain.len() + 8);
            assert_eq!(&frame[4 + 15..plain.len()], &plain[4 + 15..]);
            assert_eq!(
                read_message(&mut frame.as_slice()).unwrap(),
                Message::Advertise {
                    request_id: 1,
                    advertisement: a
                }
            );
        }
        assert_eq!(
            read_message(&mut plain.as_slice()).unwrap(),
            Message::Advertise {
                request_id: 1,
                advertisement: advert()
            }
        );
        // Anything between or beyond the two lengths is refused; the length prefix is rewritten to stay consistent.
        for extra in [1usize, 4, 7, 9, 12] {
            let mut frame = plain.clone();
            frame.extend(std::iter::repeat_n(0u8, extra));
            let body = (frame.len() - 4) as u32;
            frame[..4].copy_from_slice(&body.to_be_bytes());
            assert!(read_message(&mut frame.as_slice()).is_err(), "{extra}");
        }
    }
    #[test]
    fn rejects_previous_version() {
        let mut frame = encode(&Message::Ping { request_id: 1 }).unwrap();
        frame[8..10].copy_from_slice(&1_u16.to_be_bytes());
        assert!(read_message(&mut frame.as_slice()).is_err());
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    #[test]
    fn batch_frames_roundtrip_at_response_limit_and_reject_truncation() {
        for count in [2, 16] {
            let message = Message::ExecuteBatch {
                request_id: 19,
                peer_id: [1; 32],
                model_id: [2; 32],
                experts: (0..count as u32).rev().collect(),
                input: vec![0.5; MAX_ELEMENTS / count],
            };
            let frame = encode(&message).unwrap();
            assert!(frame.len() <= MAX_FRAME + 4);
            assert_eq!(read_message(&mut frame.as_slice()).unwrap(), message);
            for end in [0, 4, 15, 85, frame.len() - 1] {
                assert!(read_message(&mut &frame[..end]).is_err());
            }
            let mut trailing = frame[4..].to_vec();
            trailing.push(0);
            assert!(decode(&trailing).is_err());
        }
        let output = Message::BatchOutput {
            request_id: 19,
            output: vec![1.; MAX_ELEMENTS],
        };
        assert_eq!(
            read_message(&mut encode(&output).unwrap().as_slice()).unwrap(),
            output
        );
    }
    #[test]
    fn batch_ids_counts_and_total_output_are_bounded() {
        for ids in [
            vec![],
            vec![0],
            vec![0, 0],
            vec![0, MAX_EXPERTS as u32],
            (0..17).collect(),
        ] {
            assert!(validate_batch(&ids, 8).is_err());
            assert!(
                encode(&Message::ExecuteBatch {
                    request_id: 1,
                    peer_id: [0; 32],
                    model_id: [0; 32],
                    experts: ids,
                    input: vec![0.; 8]
                })
                .is_err()
            );
        }
        assert!(validate_batch(&[0, 1], MAX_ELEMENTS / 2 + 1).is_err());
        assert!(validate_batch(&[0, 1], 0).is_err());
        let message = Message::ExecuteBatch {
            request_id: 1,
            peer_id: [0; 32],
            model_id: [0; 32],
            experts: vec![0, 1],
            input: vec![f32::INFINITY],
        };
        assert!(encode(&message).is_err());
        let mut frame = encode(&Message::ExecuteBatch {
            request_id: 1,
            peer_id: [0; 32],
            model_id: [0; 32],
            experts: vec![0, 1],
            input: vec![0.],
        })
        .unwrap();
        frame[4 + 79..4 + 83].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(read_message(&mut frame.as_slice()).is_err());
    }
}

#[cfg(test)]
mod project_rows_tests {
    use super::*;
    fn message(input: Vec<f32>) -> Message {
        Message::ProjectRows {
            request_id: 31,
            peer_id: [1; 32],
            model_id: [2; 32],
            matrix: 7,
            input,
        }
    }
    #[test]
    fn project_rows_round_trips_at_the_element_limit_and_rejects_truncation_and_trailing_bytes() {
        for len in [1, 2048, MAX_ELEMENTS] {
            let original = message(vec![0.5; len]);
            let frame = encode(&original).unwrap();
            assert!(frame.len() <= MAX_FRAME + 4);
            assert_eq!(read_message(&mut frame.as_slice()).unwrap(), original);
            for end in [0, 4, 15, 79, frame.len() - 1] {
                assert!(
                    read_message(&mut &frame[..end]).is_err(),
                    "{len} cut at {end}"
                );
            }
            let mut trailing = frame[4..].to_vec();
            trailing.push(0);
            assert!(decode(&trailing).is_err());
        }
        // The reply to a request is an ordinary Output of up to MAX_ELEMENTS rows.
        let reply = Message::Output {
            request_id: 31,
            output: vec![1.; 12_576],
        };
        assert_eq!(
            read_message(&mut encode(&reply).unwrap().as_slice()).unwrap(),
            reply
        );
        assert_eq!(message(vec![1.]).request_id(), 31);
    }
    #[test]
    fn project_rows_rejects_empty_oversized_and_nonfinite_input() {
        for bad in [
            vec![],
            vec![0.; MAX_ELEMENTS + 1],
            vec![f32::NAN],
            vec![f32::INFINITY],
        ] {
            assert!(encode(&message(bad)).is_err());
        }
        let mut frame = encode(&message(vec![1., 2.])).unwrap();
        let len = frame.len();
        frame[len - 4..].copy_from_slice(&f32::NAN.to_bits().to_be_bytes());
        assert!(read_message(&mut frame.as_slice()).is_err());
        // The operation byte of an unknown future operation is still refused.
        let mut unknown = encode(&Message::Ping { request_id: 1 }).unwrap();
        unknown[10] = 11;
        assert!(read_message(&mut unknown.as_slice()).is_err());
    }
}
