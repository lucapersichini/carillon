// Frozen pre-optimization encoder from ed283e9, benchmark comparison only.
use super::{MAX_ELEMENTS, MAX_FRAME, Message, VERSION, validate_batch};
use std::io;
fn invalid(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
fn push_vector(bytes: &mut Vec<u8>, v: &[f32]) -> io::Result<()> {
    if v.is_empty() || v.len() > MAX_ELEMENTS || v.iter().any(|x| !x.is_finite()) {
        return Err(invalid("invalid tensor"));
    }
    bytes.extend_from_slice(&(v.len() as u32).to_be_bytes());
    for x in v {
        bytes.extend_from_slice(&x.to_bits().to_be_bytes());
    }
    Ok(())
}
pub fn encode(message: &Message) -> io::Result<Vec<u8>> {
    let mut body = Vec::new();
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
        // Added after this encoder was frozen.
        Message::ProjectRows { .. }
        | Message::ExecuteTokens { .. }
        | Message::ProjectRowsTokens { .. }
        | Message::AttendTokens { .. }
        | Message::AttendEnd { .. }
        | Message::ExecuteGroups { .. } => {
            return Err(invalid("unknown to the frozen encoder"));
        }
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
            validate_batch(experts, input.len())?;
            body.extend_from_slice(peer_id);
            body.extend_from_slice(model_id);
            body.extend_from_slice(&(experts.len() as u32).to_be_bytes());
            for id in experts {
                body.extend_from_slice(&id.to_be_bytes());
            }
            push_vector(&mut body, input)?;
        }
        Message::BatchOutput { output, .. } => push_vector(&mut body, output)?,
        Message::ProjectRows { .. }
        | Message::ExecuteTokens { .. }
        | Message::ProjectRowsTokens { .. }
        | Message::AttendTokens { .. }
        | Message::AttendEnd { .. }
        | Message::ExecuteGroups { .. } => {
            return Err(invalid("unknown to the frozen encoder"));
        }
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
            push_vector(&mut body, input)?;
        }
        Message::Output { output, .. } => push_vector(&mut body, output)?,
        Message::Failure { code, .. } => body.extend_from_slice(&code.to_be_bytes()),
        Message::Advertise {
            advertisement: a, ..
        } => {
            a.validate()?;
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
        }
        Message::Ping { .. } | Message::Pong { .. } | Message::Describe { .. } => {}
    }
    if body.len() > MAX_FRAME {
        return Err(invalid("frame exceeds limit"));
    }
    let mut frame = Vec::with_capacity(body.len() + 4);
    frame.extend_from_slice(&(body.len() as u32).to_be_bytes());
    frame.extend_from_slice(&body);
    Ok(frame)
}
