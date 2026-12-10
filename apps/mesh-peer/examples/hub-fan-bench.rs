//! Local reading of what the session peer pays, outside the network, to ask sixteen owners for the attention of a layer (ADR 0100, after PERF-157).
//!
//! The second launch read an exchange of 425 microseconds a layer call at the session peer, of which the sixteen lanes' own calls (send, wait, receive) took 267: the other 158 happen
//! in the session peer between the calls (the wake of fifteen threads, the wait for the slowest, the sum of sixteen vectors). This example times that part alone, at the real
//! widths (8 KB a row, sixteen owners), against two ways without a thread for each owner. It is a reading of *this machine's* loopback and scheduler: the thread handoffs are
//! comparable with a node's, the loopback is not (PERF-131), so only the differences between the variants are carried over, and only as orders of magnitude.
//!
//! `owners PORTS_FILE N` serves N connections on ports the system chooses and writes them to PORTS_FILE; `hub PORTS_FILE N ITERATIONS` asks them. Run the owners on other cores than the hub:
//! `cmd /c start "" /b /affinity FF0 hub-fan-bench owners ports.txt 16` and `cmd /c start "" /wait /b /affinity F hub-fan-bench hub ports.txt 16 3000`.
//!
//! The `Fan` below is a verbatim copy of `resident_support/remote.rs` (`Fan`), and `fan_exchange` is `AttendFan::chunk` with the owners' call in place of the model's.
use std::{
    io::{self, Read, Write},
    net::{TcpListener, TcpStream},
    sync::{Arc, Mutex, mpsc},
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const HIDDEN: usize = 2048;

// ---- the product's Fan (verbatim) -------------------------------------------------------------------------------------------------------------------------------------------
pub struct Fan<'env, J, R> {
    work: Arc<dyn Fn(usize, J) -> R + Send + Sync + 'env>,
    jobs: Vec<mpsc::Sender<J>>,
    results: Vec<mpsc::Receiver<R>>,
}
impl<'env, J: Send + 'env, R: Send + 'env> Fan<'env, J, R> {
    pub fn start_n<'scope>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        name: &str,
        lanes: usize,
        work: Arc<dyn Fn(usize, J) -> R + Send + Sync + 'env>,
    ) -> Self {
        let (mut jobs, mut results) = (Vec::new(), Vec::new());
        for lane in 1..lanes {
            let (job_sender, job_receiver) = mpsc::channel::<J>();
            let (result_sender, result_receiver) = mpsc::channel::<R>();
            let work = Arc::clone(&work);
            std::thread::Builder::new()
                .name(format!("{name}-{lane}"))
                .spawn_scoped(scope, move || {
                    while let Ok(job) = job_receiver.recv() {
                        if result_sender.send(work(lane, job)).is_err() {
                            break;
                        }
                    }
                })
                .expect("a thread for a lane of the fan");
            jobs.push(job_sender);
            results.push(result_receiver);
        }
        Self {
            work,
            jobs,
            results,
        }
    }
    pub fn lanes(&self) -> usize {
        self.jobs.len() + 1
    }
    pub fn submit(&self, lane: usize, job: J) -> Result<()> {
        self.jobs
            .get(lane.wrapping_sub(1))
            .ok_or("lane out of range for the fan")?
            .send(job)
            .map_err(|_| "a thread of the fan is gone")?;
        Ok(())
    }
    pub fn collect(&self, lane: usize) -> Result<R> {
        Ok(self
            .results
            .get(lane.wrapping_sub(1))
            .ok_or("lane out of range for the fan")?
            .recv()
            .map_err(|_| "a thread of the fan is gone")?)
    }
    pub fn run(&self, lane: usize, job: J) -> R {
        (self.work)(lane, job)
    }
}

// ---- the owners --------------------------------------------------------------------------------------------------------------------------------------------------------------
fn owners(ports_file: &str, count: usize) -> io::Result<()> {
    let mut joins = Vec::new();
    let mut listeners = Vec::new();
    for _ in 0..count {
        listeners.push(TcpListener::bind(("127.0.0.1", 0))?);
    }
    let ports: Vec<String> = listeners
        .iter()
        .map(|l| l.local_addr().map(|a| a.port().to_string()))
        .collect::<io::Result<_>>()?;
    std::fs::write(ports_file, ports.join(","))?;
    for listener in listeners {
        joins.push(std::thread::spawn(move || -> io::Result<()> {
            let (mut stream, _) = listener.accept()?;
            stream.set_nodelay(true)?;
            let (mut head, mut request, mut reply) = ([0u8; 8], Vec::new(), Vec::new());
            loop {
                if stream.read_exact(&mut head).is_err() {
                    return Ok(());
                }
                let rows = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
                let micros = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
                if rows == 0 {
                    return Ok(());
                }
                request.resize(rows * HIDDEN * 4, 0);
                stream.read_exact(&mut request)?;
                if micros > 0 {
                    let started = Instant::now();
                    while started.elapsed() < Duration::from_micros(micros as u64) {
                        std::hint::spin_loop();
                    }
                }
                if reply.len() != rows * HIDDEN * 4 {
                    reply = 1.0f32.to_le_bytes().repeat(rows * HIDDEN);
                }
                stream.write_all(&reply)?;
            }
        }));
    }
    for join in joins {
        join.join()
            .map_err(|_| io::Error::other("owner thread panicked"))??;
    }
    Ok(())
}

// ---- the session peer's side -------------------------------------------------------------------------------------------------------------------------------------------------
fn message(rows: usize, micros: u32, input: &[f32]) -> Vec<u8> {
    let mut message = Vec::with_capacity(8 + input.len() * 4);
    message.extend((rows as u32).to_le_bytes());
    message.extend(micros.to_le_bytes());
    for value in input {
        message.extend(value.to_le_bytes());
    }
    message
}
fn decode(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}
/// The sum of the owners' parts, with the check of `AttendFan::chunk`.
fn add_up(mut sum: Vec<f32>, parts: impl IntoIterator<Item = Vec<f32>>) -> Result<Vec<f32>> {
    for part in parts {
        if part.len() != sum.len() {
            return Err("an attention shard returned another number of values".into());
        }
        for (total, value) in sum.iter_mut().zip(part) {
            *total += value;
        }
    }
    if sum.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite attention sum".into());
    }
    Ok(sum)
}

struct Net {
    streams: Vec<Mutex<TcpStream>>,
}
type Job = (usize, u32, Arc<Vec<f32>>);

impl Net {
    /// What a lane of the product does: encode its own request, send it, wait for the answer, decode it.
    fn ask(&self, lane: usize, rows: usize, micros: u32, input: &[f32]) -> Result<Vec<f32>> {
        let mut stream = self.streams[lane].lock().unwrap();
        stream.write_all(&message(rows, micros, input))?;
        let mut raw = vec![0u8; input.len() * 4];
        stream.read_exact(&mut raw)?;
        Ok(decode(&raw))
    }
}

/// `AttendFan::chunk` with the owners' call: the input copied once and shared, lanes 1.. handed to their threads, lane 0 on the caller, every answer taken, the parts added.
fn fan_exchange(
    fan: &Fan<'_, Job, Result<Vec<f32>>>,
    rows: usize,
    micros: u32,
    input: &[f32],
) -> Result<Vec<f32>> {
    let owners = fan.lanes();
    let shared = Arc::new(input.to_vec());
    for lane in 1..owners {
        fan.submit(lane, (rows, micros, Arc::clone(&shared)))?;
    }
    let own = fan.run(0, (rows, micros, shared));
    let received: Vec<_> = (1..owners).map(|lane| fan.collect(lane)).collect();
    let sum = own?;
    let mut parts = Vec::with_capacity(received.len());
    for answer in received {
        parts.push(answer??);
    }
    add_up(sum, parts)
}

/// No thread for each owner: the request is encoded once (the same row goes to all), written to the sixteen streams one after the other, and the answers are read in order
/// (they are already waiting in the sockets when the first has come).
fn serial_blocking(net: &Net, rows: usize, micros: u32, input: &[f32]) -> Result<Vec<f32>> {
    let message = message(rows, micros, input);
    let mut guards: Vec<_> = net.streams.iter().map(|s| s.lock().unwrap()).collect();
    for stream in guards.iter_mut() {
        stream.write_all(&message)?;
    }
    let mut parts = Vec::with_capacity(guards.len());
    let mut raw = vec![0u8; input.len() * 4];
    for stream in guards.iter_mut() {
        stream.read_exact(&mut raw)?;
        parts.push(decode(&raw));
    }
    let mut parts = parts.into_iter();
    let first = parts.next().ok_or("no owner")?;
    add_up(first, parts)
}

/// The same, with the answers taken from the sockets without blocking, in whatever order they arrive, the thread spinning between looks.
fn serial_polling(net: &Net, rows: usize, micros: u32, input: &[f32]) -> Result<Vec<f32>> {
    let message = message(rows, micros, input);
    let mut guards: Vec<_> = net.streams.iter().map(|s| s.lock().unwrap()).collect();
    for stream in guards.iter_mut() {
        stream.write_all(&message)?;
        stream.set_nonblocking(true)?;
    }
    let want = input.len() * 4;
    let mut raw: Vec<Vec<u8>> = vec![vec![0u8; want]; guards.len()];
    let mut got = vec![0usize; guards.len()];
    let mut left = guards.len();
    while left > 0 {
        for (i, stream) in guards.iter_mut().enumerate() {
            if got[i] == want {
                continue;
            }
            match stream.read(&mut raw[i][got[i]..]) {
                Ok(0) => return Err("an owner closed".into()),
                Ok(n) => {
                    got[i] += n;
                    if got[i] == want {
                        left -= 1;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) => return Err(e.into()),
            }
        }
        std::hint::spin_loop();
    }
    for stream in guards.iter_mut() {
        stream.set_nonblocking(false)?;
    }
    let mut parts = raw.iter().map(|r| decode(r));
    let first = parts.next().ok_or("no owner")?;
    add_up(first, parts)
}

fn percentile(sorted: &[u64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p) as usize] as f64 / 1000.0
}
fn report(name: &str, rows: usize, micros: u32, mut ns: Vec<u64>) {
    ns.sort_unstable();
    println!(
        "{name:<26} rows {rows:>2}  owner work {micros:>3} us   median {:>7.1}  p90 {:>7.1}  p99 {:>7.1}  us",
        percentile(&ns, 0.5),
        percentile(&ns, 0.9),
        percentile(&ns, 0.99)
    );
}
fn measure(iterations: usize, mut once: impl FnMut() -> Result<Vec<f32>>) -> Result<Vec<u64>> {
    for _ in 0..iterations / 10 {
        once()?;
    }
    let mut ns = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let started = Instant::now();
        let sum = once()?;
        ns.push(started.elapsed().as_nanos() as u64);
        if sum.is_empty() {
            return Err("empty".into());
        }
    }
    Ok(ns)
}

fn hub(ports_file: &str, count: usize, iterations: usize) -> Result<()> {
    let mut streams = Vec::new();
    let ports: Vec<u16> = loop {
        match std::fs::read_to_string(ports_file) {
            Ok(text) if text.split(',').count() == count => {
                break text
                    .split(',')
                    .map(|p| p.parse())
                    .collect::<std::result::Result<_, _>>()?;
            }
            _ => std::thread::sleep(Duration::from_millis(50)),
        }
    };
    for port in ports {
        let stream = TcpStream::connect(("127.0.0.1", port))?;
        stream.set_nodelay(true)?;
        streams.push(Mutex::new(stream));
    }
    let net = Net { streams };
    println!(
        "hub: {count} owners, {iterations} exchanges for each line, 8 KB a row each way to each owner\n"
    );
    for micros in [0u32, 90] {
        for rows in [1usize, 5, 16] {
            let input: Vec<f32> = (0..rows * HIDDEN).map(|i| (i % 7) as f32 * 0.25).collect();
            // The product's fan.
            let ns = std::thread::scope(|scope| -> Result<Vec<u64>> {
                let work: Arc<dyn Fn(usize, Job) -> Result<Vec<f32>> + Send + Sync + '_> =
                    Arc::new(|lane, (rows, micros, input): Job| {
                        net.ask(lane, rows, micros, &input)
                    });
                let fan = Fan::start_n(scope, "lane", count, work);
                let ns = measure(iterations, || fan_exchange(&fan, rows, micros, &input))?;
                drop(fan);
                Ok(ns)
            })?;
            report("fan (16 threads, channels)", rows, micros, ns);
            report(
                "one thread, blocking reads",
                rows,
                micros,
                measure(iterations, || serial_blocking(&net, rows, micros, &input))?,
            );
            report(
                "one thread, polling reads",
                rows,
                micros,
                measure(iterations, || serial_polling(&net, rows, micros, &input))?,
            );
        }
        println!();
    }
    // No socket at all: the handoff of the fan alone against a loop, the lanes answering a vector they already hold.
    println!("without any socket (the lanes return a vector at once):");
    for rows in [1usize, 5, 16] {
        let input: Vec<f32> = (0..rows * HIDDEN).map(|i| (i % 7) as f32 * 0.25).collect();
        let ready = Arc::new(vec![1.0f32; rows * HIDDEN]);
        let ns = std::thread::scope(|scope| -> Result<Vec<u64>> {
            let work: Arc<dyn Fn(usize, Job) -> Result<Vec<f32>> + Send + Sync + '_> =
                Arc::new(|_, (_, _, _): Job| Ok((*ready).clone()));
            let fan = Fan::start_n(scope, "lane", count, work);
            let ns = measure(iterations, || fan_exchange(&fan, rows, 0, &input))?;
            drop(fan);
            Ok(ns)
        })?;
        report("fan, no socket", rows, 0, ns);
        report(
            "loop, no socket",
            rows,
            0,
            measure(iterations, || {
                let shared = input.to_vec();
                add_up(shared, (1..count).map(|_| (*ready).clone()))
            })?,
        );
    }
    for stream in &net.streams {
        let mut stream = stream.lock().unwrap();
        stream.write_all(&message(0, 0, &[]))?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("owners") if a.len() == 3 => Ok(owners(&a[1], a[2].parse()?)?),
        Some("hub") if a.len() == 4 => hub(&a[1], a[2].parse()?, a[3].parse()?),
        _ => Err("usage: hub-fan-bench owners PORTS_FILE N | hub PORTS_FILE N ITERATIONS".into()),
    }
}
