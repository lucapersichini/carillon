//! Matched loopback probe of the real CLI provider; no synthetic telemetry writes.
use mesh_engine::{Config, ReferenceBackend};
use mesh_peer::{Peer, Transport, session::SessionTransport};
use mesh_protocol::Message;
use std::{
    io,
    time::{Duration, Instant},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let address = std::env::args()
        .nth(1)
        .ok_or("missing loopback address")?
        .parse()?;
    let reference = Peer::new(Config {
        experts: 16,
        ..Config::default()
    })?;
    let transport = SessionTransport::new(None);
    let timeout = Duration::from_secs(5);
    let a = match transport.invoke(address, &Message::Describe { request_id: 1 }, timeout)? {
        Message::Advertise { advertisement, .. } => advertisement,
        _ => return Err("missing metadata".into()),
    };
    if a.model_id != reference.model().fingerprint() {
        return Err("incompatible model".into());
    }
    assert_eq!(
        transport.invoke(address, &Message::Ping { request_id: 2 }, timeout)?,
        Message::Pong { request_id: 2 }
    );
    let input = reference.model().input();
    let expected = reference
        .model()
        .execute_expert(0, &input, &ReferenceBackend)?;
    let mut samples = Vec::with_capacity(100);
    for index in 0..100 {
        let message = Message::Execute {
            request_id: 3 + index,
            peer_id: a.peer_id,
            model_id: a.model_id,
            expert: 0,
            input: input.clone(),
        };
        let start = Instant::now();
        let reply = transport.invoke(address, &message, timeout)?;
        samples.push(start.elapsed().as_secs_f64() * 1e6);
        let Message::Output { output, .. } = reply else {
            return Err("invalid expert reply".into());
        };
        if output
            .iter()
            .map(|x| x.to_bits())
            .ne(expected.iter().map(|x| x.to_bits()))
        {
            return Err("numerical mismatch".into());
        }
    }
    let mut combined = expected;
    combined.extend(
        reference
            .model()
            .execute_expert(1, &input, &ReferenceBackend)?,
    );
    let reply = transport.invoke(
        address,
        &Message::ExecuteBatch {
            request_id: 103,
            peer_id: a.peer_id,
            model_id: a.model_id,
            experts: vec![0, 1],
            input: input.clone(),
        },
        timeout,
    )?;
    let Message::BatchOutput { output, .. } = reply else {
        return Err("batch rejected".into());
    };
    if output
        .iter()
        .map(|x| x.to_bits())
        .ne(combined.iter().map(|x| x.to_bits()))
    {
        return Err("batch mismatch".into());
    }
    for (id, model, values, code) in [(104, [0; 32], input, 3), (105, a.model_id, vec![1.], 1)] {
        assert_eq!(
            transport.invoke(
                address,
                &Message::Execute {
                    request_id: id,
                    peer_id: a.peer_id,
                    model_id: model,
                    expert: 0,
                    input: values
                },
                timeout
            )?,
            Message::Failure {
                request_id: id,
                code
            }
        );
    }
    let stats = transport.stats()?;
    if stats.connections != 1 || stats.requests != 105 || stats.failures != 0 {
        return Err(io::Error::other("unexpected session accounting").into());
    }
    transport.disconnect()?;
    println!(
        "{{\"command\":\"runtime-etw-client\",\"verified_experts\":102,\"verified_failures\":2,\"requests\":105,\"connections\":1,\"samples_us\":{samples:?}}}"
    );
    Ok(())
}
