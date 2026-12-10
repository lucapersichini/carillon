//! Laboratory (ADR 0092): what the product's own transport spends on the numbers of a message, on one machine and without the cloud. Part A times the
//! codec of `mesh-protocol` alone (encoding and decoding a vector of floats, against copying the same bytes and scanning the same floats for finiteness).
//! Part B times a whole ask of the rows over the product's encrypted persistent session on the loopback, as the session peer's lane makes it, with the
//! owner's computation subtracted (the rows count it) and a bare TCP echo of the same sizes subtracted too; what is left is the transport's own cost.
use mesh_engine::{Config, bf16::Bf16Tensor};
use mesh_peer::{
    Peer,
    dense_rows::{DenseRows, matrix},
    session::SessionTransport,
    tls::{TlsPeerSet, init_identity},
};
use mesh_protocol::{Message, decode, encode_into};
use std::hint::black_box;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const INPUT: usize = 2048;
const ROWS: usize = 768;

/// The median over 21 samples of the microseconds one call takes, each sample being many calls.
fn per_call_us(mut f: impl FnMut()) -> f64 {
    for _ in 0..50 {
        f();
    }
    let mut samples = Vec::new();
    for _ in 0..21 {
        let clock = Instant::now();
        for _ in 0..200 {
            f();
        }
        samples.push(clock.elapsed().as_secs_f64() * 1e6 / 200.);
    }
    samples.sort_by(f64::total_cmp);
    samples[10]
}

/// Part A2: the same decode of one request's frame (2,048 floats) on 1, 4 and 8 threads at once, as the lanes of the session peer and the threads of an
/// owner do: microseconds a call. A memory allocator that slows down when threads allocate together shows here as a time that grows with the threads.
fn allocation() {
    println!();
    println!(
        "A2. decoding a 2,048-float frame on several threads at once, microseconds a call (one allocation of 8 KB each)"
    );
    let message = Message::Output {
        request_id: 1,
        output: floats(2048),
    };
    let mut frame = Vec::new();
    encode_into(&message, &mut frame).expect("encodes");
    let frame = Arc::new(frame);
    for threads in [1usize, 2, 4, 8] {
        let calls = 4000usize;
        let barrier = Arc::new(std::sync::Barrier::new(threads + 1));
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let (frame, barrier) = (Arc::clone(&frame), Arc::clone(&barrier));
                std::thread::spawn(move || {
                    for _ in 0..200 {
                        black_box(decode(black_box(&frame[4..])).expect("decodes"));
                    }
                    barrier.wait();
                    let clock = Instant::now();
                    for _ in 0..calls {
                        black_box(decode(black_box(&frame[4..])).expect("decodes"));
                    }
                    clock.elapsed().as_secs_f64() * 1e6 / calls as f64
                })
            })
            .collect();
        barrier.wait();
        let times: Vec<f64> = handles
            .into_iter()
            .map(|h| h.join().expect("joins"))
            .collect();
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        let worst = times.iter().copied().fold(0., f64::max);
        println!(
            "   {threads} threads: {mean:>6.2} us a call on average, {worst:>6.2} us for the slowest"
        );
    }
}

fn floats(n: usize) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.37).sin()).collect()
}

/// Part A: nanoseconds per float of the codec, of a copy of the same bytes and of a scan for finiteness.
fn codec() {
    println!("A. codec of mesh-protocol, nanoseconds per float (microseconds a call in brackets)");
    println!("   floats  encode      decode      copy bytes  scan finite");
    for n in [768, 2048, 10_240, 32_768] {
        let v = floats(n);
        let message = Message::Output {
            request_id: 1,
            output: v.clone(),
        };
        let mut frame = Vec::new();
        encode_into(&message, &mut frame).expect("encodes");
        let encode = per_call_us(|| {
            encode_into(black_box(&message), &mut frame).expect("encodes");
        });
        let bytes = frame.clone();
        let decoding = per_call_us(|| {
            black_box(decode(black_box(&bytes[4..])).expect("decodes"));
        });
        let copy = per_call_us(|| {
            black_box(black_box(&bytes).clone());
        });
        let scan = per_call_us(|| {
            black_box(black_box(&v).iter().all(|x| x.is_finite()));
        });
        let per = |us: f64| us * 1000. / n as f64;
        println!(
            "   {n:>6}  {:>5.2} ({:>5.1})  {:>5.2} ({:>5.1})  {:>5.2} ({:>5.1})  {:>5.2} ({:>5.1})",
            per(encode),
            encode,
            per(decoding),
            decoding,
            per(copy),
            copy,
            per(scan),
            scan
        );
    }
}

/// A bare echo on the loopback: it reads `request` bytes and writes `reply` bytes, as the frames of an ask would, with nothing of ours.
fn raw_echo(request: usize, reply: usize) -> Result<f64> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let address = listener.local_addr()?;
    std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let _ = stream.set_nodelay(true);
            let (mut inbound, outbound) = (vec![0u8; request], vec![0u8; reply]);
            while stream.read_exact(&mut inbound).is_ok() {
                if stream.write_all(&outbound).is_err() {
                    break;
                }
            }
        }
    });
    let mut stream = TcpStream::connect(address)?;
    stream.set_nodelay(true)?;
    let (outbound, mut inbound) = (vec![0u8; request], vec![0u8; reply]);
    Ok(per_call_us(|| {
        stream.write_all(&outbound).expect("writes");
        stream.read_exact(&mut inbound).expect("reads");
    }))
}

/// Part B: an ask of the rows over the encrypted persistent session on the loopback.
fn session() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("mesh-wire-bench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let (a, b) = (dir.join("a"), dir.join("b"));
    init_identity(&a)?;
    init_identity(&b)?;
    let server_set = TlsPeerSet::load(
        &a.join("cert.der"),
        &a.join("key.der"),
        &[b.join("cert.der")],
    )?;
    let client_set = TlsPeerSet::load(
        &b.join("cert.der"),
        &b.join("key.der"),
        &[a.join("cert.der")],
    )?;
    let config = || Config {
        experts: 4,
        top_k: 2,
        input_size: INPUT,
        hidden_size: 16,
        ..Config::default()
    };
    let words: Vec<u16> = (0..ROWS * INPUT)
        .map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u16 & 0x807f) | 0x3c00)
        .collect();
    let weights = Bf16Tensor::new(ROWS, INPUT, words, ROWS * INPUT * 2)?;
    let server = Arc::new(
        Peer::new(config())?
            .with_dense_rows(DenseRows::new(matrix::attention_qkv(0), 0, weights))?
            .authenticated(server_set.server_transport()),
    );
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let address: SocketAddr = listener.local_addr()?;
    let serving = Arc::clone(&server);
    let tls = server_set.clone();
    std::thread::spawn(move || {
        let _ = serving.serve_tls_persistent(
            listener,
            100_000,
            Duration::from_secs(60),
            tls.server_transport(),
        );
    });
    let client = Peer::new(config())?;
    let transport =
        SessionTransport::new(Some(client_set.iter().next().ok_or("no client transport")?));
    let timeout = Duration::from_secs(10);
    let ad = client.describe_with(&transport, address, timeout)?;
    println!();
    println!(
        "B. an ask of the rows over the encrypted persistent session on the loopback, microseconds (median of the asks)"
    );
    println!(
        "   tokens  whole ask  owner computes  bare echo  transport's own   ns per float of the transport's own"
    );
    for tokens in [1usize, 2, 5, 16] {
        let input: Vec<f32> = floats(INPUT * tokens);
        let ask = || {
            if tokens == 1 {
                client.project_rows_with(
                    &transport,
                    address,
                    &input,
                    timeout,
                    &ad,
                    matrix::attention_qkv(0),
                    ROWS,
                )
            } else {
                client.project_rows_tokens_with(
                    &transport,
                    address,
                    &input,
                    tokens,
                    timeout,
                    &ad,
                    matrix::attention_qkv(0),
                    ROWS,
                )
            }
            .expect("the ask is answered")
        };
        for _ in 0..40 {
            black_box(ask());
        }
        let before = server.dense_rows()[0].service();
        let mut samples = Vec::new();
        for _ in 0..400 {
            let clock = Instant::now();
            black_box(ask());
            samples.push(clock.elapsed().as_secs_f64() * 1e6);
        }
        let after = server.dense_rows()[0].service();
        samples.sort_by(f64::total_cmp);
        let whole = samples[samples.len() / 2];
        let (calls, nanos) = if tokens == 1 {
            (
                after.single_calls - before.single_calls,
                after.single_nanos - before.single_nanos,
            )
        } else {
            (
                after.multi_calls - before.multi_calls,
                after.multi_nanos - before.multi_nanos,
            )
        };
        let computes = nanos as f64 / calls as f64 / 1000.;
        let echo = raw_echo(INPUT * 4 * tokens, ROWS * 4 * tokens)?;
        let own = whole - computes - echo;
        let numbers = (INPUT + ROWS) * tokens;
        println!(
            "   {tokens:>6}  {whole:>9.1}  {computes:>14.1}  {echo:>9.1}  {own:>15.1}   {:>5.1}",
            own * 1000. / numbers as f64
        );
    }
    let _ = std::fs::remove_dir_all(dir);
    Ok(())
}

fn main() -> Result<()> {
    codec();
    allocation();
    if std::env::args().nth(1).as_deref() == Some("codec") {
        return Ok(());
    }
    session()?;
    Ok(())
}
