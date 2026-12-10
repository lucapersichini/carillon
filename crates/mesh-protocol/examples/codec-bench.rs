//! CPU codec comparison only; no transport/TLS/inference timing.
use mesh_protocol::{
    MAX_ELEMENTS, MAX_FRAME, Message, VERSION, encode, encode_into, read_message,
    read_next_message_buffered, validate_batch,
};
#[cfg(not(feature = "bench-allocation-metrics"))]
use std::time::Instant;
use std::{hint::black_box, io};
#[cfg(feature = "bench-allocation-metrics")]
#[path = "../../mesh-engine/examples/support/counting.rs"]
mod counting;
#[path = "support/legacy.rs"]
mod legacy;
#[cfg(feature = "bench-allocation-metrics")]
#[global_allocator]
static ALLOCATOR: counting::Counter = counting::Counter;

fn execute(
    candidate: usize,
    message: &Message,
    wire: &[u8],
    tx: &mut Vec<u8>,
    rx: &mut Vec<u8>,
) -> io::Result<()> {
    match candidate {
        0 => {
            black_box(legacy::encode(black_box(message))?);
        }
        1 => {
            black_box(encode(black_box(message))?);
        }
        2 => {
            encode_into(black_box(message), tx)?;
            black_box(tx.as_slice());
        }
        3 => {
            black_box(read_message(&mut black_box(wire))?);
        }
        4 => {
            black_box(read_next_message_buffered(&mut black_box(wire), rx)?);
        }
        _ => unreachable!(),
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let instrumented = cfg!(feature = "bench-allocation-metrics");
    let (trials, iterations) = if instrumented { (1, 8) } else { (5, 40) };
    let timing_repetitions = if instrumented { 1 } else { 64 };
    let mut rows = Vec::with_capacity(3 * 3 * trials * iterations * 5);
    println!(
        "{{\"command\":\"codec-metadata\",\"allocator_instrumented\":{instrumented},\"samples_buffered\":true,\"timing_repetitions\":{timing_repetitions},\"trials\":{trials},\"iterations\":{iterations},\"wire_version\":2,\"legacy_base\":\"ed283e9\"}}"
    );
    for size in [32, 1024, 32768] {
        // Include finite signed zero and varying values. Inputs are prepared outside timers.
        let input: Vec<f32> = (0..size)
            .map(|i| {
                if i % 17 == 0 {
                    -0.
                } else {
                    (i % 31) as f32 / 31. - 0.5
                }
            })
            .collect();
        for (kind, message) in [
            (
                "execute",
                Message::Execute {
                    request_id: 42,
                    peer_id: [1; 32],
                    model_id: [2; 32],
                    expert: 7,
                    input: input.clone(),
                },
            ),
            (
                "output",
                Message::Output {
                    request_id: 42,
                    output: input.clone(),
                },
            ),
            (
                "batch",
                Message::ExecuteBatch {
                    request_id: 42,
                    peer_id: [1; 32],
                    model_id: [2; 32],
                    experts: vec![7, 3],
                    input: input.clone(),
                },
            ),
        ] {
            let wire = legacy::encode(&message)?;
            assert_eq!(wire, encode(&message)?);
            let mut tx = Vec::new();
            let mut rx = Vec::new();
            encode_into(&message, &mut tx)?;
            assert_eq!(tx, wire);
            assert_eq!(
                read_next_message_buffered(&mut wire.as_slice(), &mut rx)?,
                Some(read_message(&mut wire.as_slice())?)
            );
            for trial in 0..trials {
                for candidate in 0..5 {
                    for _ in 0..8 {
                        execute(candidate, &message, &wire, &mut tx, &mut rx)?;
                    }
                }
                for iteration in 0..iterations {
                    for offset in 0..5 {
                        let candidate = (offset + iteration + trial) % 5;
                        #[cfg(not(feature = "bench-allocation-metrics"))]
                        {
                            let start = Instant::now();
                            for _ in 0..timing_repetitions {
                                execute(candidate, &message, &wire, &mut tx, &mut rx)?;
                            }
                            rows.push((
                                size,
                                kind,
                                trial,
                                iteration,
                                candidate,
                                start.elapsed().as_secs_f64() * 1e6 / timing_repetitions as f64,
                            ));
                        }
                        #[cfg(feature = "bench-allocation-metrics")]
                        {
                            let (result, counts) = counting::measure(|| {
                                execute(candidate, &message, &wire, &mut tx, &mut rx)
                            });
                            result?;
                            rows.push((size, kind, trial, iteration, candidate, counts));
                        }
                    }
                }
            }
        }
    }
    for (size, kind, trial, iteration, candidate, value) in rows {
        let candidate = [
            "legacy-encode",
            "single-encode",
            "reused-encode",
            "owned-read",
            "reused-read",
        ][candidate];
        #[cfg(not(feature = "bench-allocation-metrics"))]
        println!(
            "{{\"command\":\"codec-timing\",\"size\":{size},\"kind\":\"{kind}\",\"trial\":{trial},\"iteration\":{iteration},\"candidate\":\"{candidate}\",\"elapsed_us\":{value}}}"
        );
        #[cfg(feature = "bench-allocation-metrics")]
        println!(
            "{{\"command\":\"codec-allocations\",\"size\":{size},\"kind\":\"{kind}\",\"trial\":{trial},\"iteration\":{iteration},\"candidate\":\"{candidate}\",\"alloc\":{},\"alloc_zeroed\":{},\"realloc\":{},\"dealloc\":{},\"requested_bytes\":{}}}",
            value.alloc, value.zero, value.realloc, value.free, value.requested_bytes
        );
    }
    Ok(())
}
