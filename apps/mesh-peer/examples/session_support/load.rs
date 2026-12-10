//! Repeated fixed two-step trajectories; not longer-context generation.
use mesh_model::Result;
use mesh_peer::{
    session_rpc::{self, Code, Command, Outcome},
    tls::TlsTransport,
};
use serde_json::json;
use std::{
    io::{self, Write},
    path::Path,
    time::{Duration, Instant},
};

pub fn run(a: &[String]) -> Result<()> {
    if a.len() != 8 {
        return Err("load IDENTITY TRUST ADDRESS START ROUNDS DELAY_MS SEQUENCE_BASE".into());
    }
    let rounds: usize = a[5].parse()?;
    let delay: u64 = a[6].parse()?;
    let base: u64 = a[7].parse()?;
    if !(1..=3).contains(&rounds) || delay > 1500 || !(1..=10000).contains(&base) {
        return Err("load limits: rounds1..3, delay0..1500ms, sequence base1..10000".into());
    }
    let identity = Path::new(&a[1]);
    let tls = TlsTransport::load(
        &identity.join("cert.der"),
        &identity.join("key.der"),
        Path::new(&a[2]),
    )?;
    let address = a[3].parse()?;
    let invoke = |n, c| session_rpc::invoke(&tls, address, n, c, Duration::from_secs(50));
    let mut sequence = base;
    let expect = |actual: Outcome, code: Code| -> Result<()> {
        if actual.code != code {
            Err(format!("load expected {code:?}, received {actual:?}").into())
        } else {
            Ok(())
        }
    };
    expect(invoke(sequence, Command::Open)?, Code::Opened)?;
    println!("{}", json!({"ready":true}));
    io::stdout().flush()?;
    let wait = Instant::now();
    while !Path::new(&a[4]).exists() {
        if wait.elapsed() > Duration::from_secs(10) {
            return Err("load start deadline".into());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let start = Instant::now();
    let mut predictions = Vec::new();
    for round in 0..rounds {
        if round > 0 {
            sequence += 1;
            expect(invoke(sequence, Command::Open)?, Code::Opened)?;
        }
        for (position, token) in [(0, 806), (1, 2181)] {
            std::thread::sleep(Duration::from_millis(delay));
            sequence += 1;
            let clock = Instant::now();
            let output = invoke(sequence, Command::Next(position))?;
            if output
                != (Outcome {
                    code: Code::Token,
                    position: position + 1,
                    token: Some(token),
                })
            {
                return Err(format!("load prediction mismatch: {output:?}").into());
            }
            predictions.push(json!({"round":round,"position":position,"sequence":sequence,"wall_ms":clock.elapsed().as_secs_f64()*1000.,"next_token_id":token}));
            if position == 0 {
                expect(invoke(sequence, Command::Next(1))?, Code::Replay)?;
                sequence += 1;
                expect(invoke(sequence, Command::Next(0))?, Code::WrongPosition)?;
            }
        }
        sequence += 1;
        let state = invoke(sequence, Command::Status)?;
        if state.code != Code::State || state.position != 2 || state.token != Some(2181) {
            return Err("load status mismatch".into());
        }
        sequence += 1;
        expect(invoke(sequence, Command::Cancel)?, Code::Cancelled)?;
        sequence += 1;
        expect(invoke(sequence, Command::Next(2))?, Code::NotOpen)?;
    }
    println!(
        "{}",
        json!({"status":"passed","rounds":rounds,"delay_ms":delay,"sequence_base":base,"wall_ms":start.elapsed().as_secs_f64()*1000.,"predictions":predictions,"scope":"repeated two-prediction trajectories with K/V reset between rounds; no automatic retry"})
    );
    Ok(())
}
