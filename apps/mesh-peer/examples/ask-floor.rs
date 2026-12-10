//! Cloud-only laboratory (ADR 0091): what one ask of the owners costs apart from their computation. No model, no key, no certificate: the frames are zeros.
//! `ask-floor echo BIND` answers frames until a client says to stop; `ask-floor run REMOTE[,REMOTE..]` measures, against an echo of its own on the loopback
//! and the echoes at the remote addresses, what handing a job to a thread costs, what a TCP round trip costs at the sizes of a decode step's ask and of a
//! prompt's, and what fanning an ask out to several connections costs with a thread for each (as the session peer does) and from one thread. It prints one line of JSON.
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Work = Box<dyn FnMut() -> std::io::Result<()> + Send>;
/// A frame is two little-endian u32 (the bytes that follow, the bytes of the answer) and then the bytes; a request of this length ends the echo.
const QUIT: u32 = u32::MAX;
/// Largest request or answer an echo accepts.
const LIMIT: usize = 1 << 20;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("echo") if a.len() == 2 => {
            serve(TcpListener::bind(&a[1])?);
            Ok(())
        }
        Some("run") if a.len() == 2 => {
            let remotes: Vec<String> = a[1].split(',').map(str::to_owned).collect();
            println!("{}", run(&remotes, 1)?.render());
            Ok(())
        }
        _ => Err("ask-floor echo BIND | ask-floor run REMOTE[,REMOTE..]".into()),
    }
}

/// Answers every connection on a thread of its own until a client sends the request that ends the echo.
fn serve(listener: TcpListener) {
    for stream in listener.incoming().flatten() {
        std::thread::spawn(move || {
            let _ = echo(stream);
        });
    }
}

fn echo(mut stream: TcpStream) -> std::io::Result<()> {
    stream.set_nodelay(true)?;
    let mut header = [0u8; 8];
    let (mut request, mut answer) = (Vec::new(), Vec::new());
    loop {
        if stream.read_exact(&mut header).is_err() {
            return Ok(());
        }
        let length = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        let reply = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        if length == QUIT {
            std::process::exit(0);
        }
        if length as usize > LIMIT || reply > LIMIT {
            return Err(ErrorKind::InvalidData.into());
        }
        request.resize(length as usize, 0);
        stream.read_exact(&mut request)?;
        answer.resize(reply, 0);
        stream.write_all(&answer)?;
    }
}

/// A request and the size of its answer, as one frame ready to be written.
struct Shape {
    name: &'static str,
    frame: Vec<u8>,
    answer: usize,
}

fn shape(name: &'static str, request: usize, answer: usize) -> Shape {
    let mut frame = Vec::with_capacity(8 + request);
    frame.extend_from_slice(&(request as u32).to_le_bytes());
    frame.extend_from_slice(&(answer as u32).to_le_bytes());
    frame.resize(8 + request, 0);
    Shape {
        name,
        frame,
        answer,
    }
}

/// One connection to an echo.
struct Link {
    stream: TcpStream,
    answer: Vec<u8>,
}

impl Link {
    /// Connects, trying again for up to a minute: an echo started through the node's agent may not be listening yet.
    fn open(address: &str) -> Result<Self> {
        let deadline = Instant::now() + std::time::Duration::from_secs(60);
        let stream = loop {
            match TcpStream::connect(address) {
                Ok(stream) => break stream,
                Err(error) if Instant::now() >= deadline => return Err(error.into()),
                Err(_) => std::thread::sleep(std::time::Duration::from_millis(250)),
            }
        };
        stream.set_nodelay(true)?;
        Ok(Self {
            stream,
            answer: Vec::new(),
        })
    }
    fn send(&mut self, shape: &Shape) -> std::io::Result<()> {
        self.stream.write_all(&shape.frame)
    }
    fn receive(&mut self, shape: &Shape) -> std::io::Result<()> {
        self.answer.resize(shape.answer, 0);
        self.stream.read_exact(&mut self.answer)
    }
    fn ask(&mut self, shape: &Shape) -> std::io::Result<()> {
        self.send(shape)?;
        self.receive(shape)
    }
    /// The same wait without sleeping: the socket is polled until the answer is whole (two calls to change the mode are in the time).
    fn receive_polling(&mut self, shape: &Shape) -> std::io::Result<()> {
        self.answer.resize(shape.answer, 0);
        self.stream.set_nonblocking(true)?;
        let mut done = 0;
        let result = loop {
            if done == self.answer.len() {
                break Ok(());
            }
            match self.stream.read(&mut self.answer[done..]) {
                Ok(0) => break Err(ErrorKind::UnexpectedEof.into()),
                Ok(n) => done += n,
                Err(e) if e.kind() == ErrorKind::WouldBlock => std::hint::spin_loop(),
                Err(e) => break Err(e),
            }
        };
        self.stream.set_nonblocking(false)?;
        result
    }
}

/// Microseconds each of `n` calls took, after a warm-up.
fn measure(n: usize, mut f: impl FnMut() -> std::io::Result<()>) -> Result<Stats> {
    for _ in 0..n / 10 + 20 {
        f()?;
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let clock = Instant::now();
        f()?;
        out.push(clock.elapsed().as_secs_f64() * 1e6);
    }
    Ok(Stats::of(out))
}

/// The microseconds of a case: how many calls, and the minimum, the 10th, 50th, 90th and 99th percentile and the mean.
#[derive(Debug)]
struct Stats {
    n: usize,
    min: f64,
    p10: f64,
    p50: f64,
    p90: f64,
    p99: f64,
    mean: f64,
}

impl Stats {
    fn of(mut samples: Vec<f64>) -> Self {
        samples.sort_by(f64::total_cmp);
        let at = |q: f64| samples[((samples.len() - 1) as f64 * q).round() as usize];
        Self {
            n: samples.len(),
            min: samples[0],
            p10: at(0.1),
            p50: at(0.5),
            p90: at(0.9),
            p99: at(0.99),
            mean: samples.iter().sum::<f64>() / samples.len() as f64,
        }
    }
    fn render(&self) -> String {
        format!(
            "{{\"n\":{},\"min\":{:.1},\"p10\":{:.1},\"p50\":{:.1},\"p90\":{:.1},\"p99\":{:.1},\"mean\":{:.1}}}",
            self.n, self.min, self.p10, self.p50, self.p90, self.p99, self.mean
        )
    }
}

/// The cases of one group, in the order they ran.
#[derive(Default)]
struct Cases(Vec<(String, Stats)>);

impl Cases {
    fn add(&mut self, name: impl Into<String>, stats: Stats) {
        self.0.push((name.into(), stats));
    }
    fn render(&self) -> String {
        let items: Vec<String> = self
            .0
            .iter()
            .map(|(name, stats)| format!("\"{name}\":{}", stats.render()))
            .collect();
        format!("{{{}}}", items.join(","))
    }
}

/// Everything a run measured.
struct Report {
    cpus: usize,
    remotes: usize,
    threads: Cases,
    loopback: Cases,
    remote: Cases,
    polling: Cases,
    fan: Cases,
}

impl Report {
    fn render(&self) -> String {
        format!(
            "{{\"schema\":\"mesh-ask-floor-v1\",\"cpus\":{},\"remotes\":{},\"threads\":{},\"tcp_loopback\":{},\"tcp_remote\":{},\"tcp_remote_polling\":{},\"fan\":{}}}",
            self.cpus,
            self.remotes,
            self.threads.render(),
            self.loopback.render(),
            self.remote.render(),
            self.polling.render(),
            self.fan.render()
        )
    }
}

/// Threads that wait for a job on a channel and answer on another, as the session peer's fan does; the caller runs the first piece of work itself.
struct Pool {
    local: Work,
    jobs: Vec<mpsc::Sender<()>>,
    results: Vec<mpsc::Receiver<std::io::Result<()>>>,
    handles: Vec<JoinHandle<()>>,
}

impl Pool {
    fn start(mut works: Vec<Work>) -> Self {
        let local = works.remove(0);
        let (mut jobs, mut results, mut handles) = (Vec::new(), Vec::new(), Vec::new());
        for mut work in works {
            let (job_sender, job_receiver) = mpsc::channel::<()>();
            let (result_sender, result_receiver) = mpsc::channel();
            handles.push(std::thread::spawn(move || {
                while job_receiver.recv().is_ok() {
                    if result_sender.send(work()).is_err() {
                        break;
                    }
                }
            }));
            jobs.push(job_sender);
            results.push(result_receiver);
        }
        Self {
            local,
            jobs,
            results,
            handles,
        }
    }
    /// Hands the work to every thread, does its own, and waits for all.
    fn ask(&mut self) -> std::io::Result<()> {
        let broken = || std::io::Error::from(ErrorKind::BrokenPipe);
        for job in &self.jobs {
            job.send(()).map_err(|_| broken())?;
        }
        let mut outcome = (self.local)();
        for result in &self.results {
            let answer = result.recv().map_err(|_| broken())?;
            if outcome.is_ok() {
                outcome = answer;
            }
        }
        outcome
    }
    fn stop(self) {
        drop(self.jobs);
        for handle in self.handles {
            let _ = handle.join();
        }
    }
}

/// The same hand-off with both sides spinning on a counter instead of sleeping on a channel.
fn spinning_pingpong(n: usize) -> Result<Stats> {
    let (go, done, stop) = (
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicBool::new(false)),
    );
    let worker = {
        let (go, done, stop) = (go.clone(), done.clone(), stop.clone());
        std::thread::spawn(move || {
            let mut seen = 0;
            loop {
                while go.load(Ordering::Acquire) == seen {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    std::hint::spin_loop();
                }
                seen += 1;
                done.store(seen, Ordering::Release);
            }
        })
    };
    let mut round = 0;
    let stats = measure(n, || {
        round += 1;
        go.store(round, Ordering::Release);
        while done.load(Ordering::Acquire) != round {
            std::hint::spin_loop();
        }
        Ok(())
    });
    stop.store(true, Ordering::Relaxed);
    let _ = worker.join();
    stats
}

/// `k` connections: the first to the echo on the loopback (the owner of the session peer's own node), the others spread over the remote echoes.
fn links(k: usize, local: &str, remotes: &[String]) -> Result<Vec<Link>> {
    (0..k)
        .map(|i| match (i, remotes.len()) {
            (0, _) | (_, 0) => Link::open(local),
            (i, n) => Link::open(&remotes[(i - 1) % n]),
        })
        .collect()
}

/// `scale` divides the number of calls of every case (the tests use a large one).
fn run(remotes: &[String], scale: usize) -> Result<Report> {
    let n = |x: usize| (x / scale).max(40);
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let local = listener.local_addr()?.to_string();
    std::thread::spawn(move || serve(listener));
    let shapes = [
        shape("tiny", 64, 64),
        shape("decode", 8_200, 3_080),
        shape("prompt5", 40_968, 15_368),
        shape("prompt16", 131_080, 49_160),
    ];
    let count = |s: &Shape, x: usize| n(if s.name == "prompt16" { x / 3 } else { x });
    let mut report = Report {
        cpus: std::thread::available_parallelism().map_or(0, |n| n.get()),
        remotes: remotes.len(),
        threads: Cases::default(),
        loopback: Cases::default(),
        remote: Cases::default(),
        polling: Cases::default(),
        fan: Cases::default(),
    };
    report
        .threads
        .add("spinning_pingpong", spinning_pingpong(n(4000))?);
    for k in [2, 4, 8, 16] {
        let mut pool = Pool::start((0..k).map(|_| Box::new(|| Ok(())) as Work).collect());
        report.threads.add(
            format!("sleeping_fan_k{k}"),
            measure(n(4000), || pool.ask())?,
        );
        pool.stop();
    }
    let mut link = Link::open(&local)?;
    for s in &shapes {
        report
            .loopback
            .add(s.name, measure(count(s, 3000), || link.ask(s))?);
    }
    if !remotes.is_empty() {
        let mut far = Link::open(&remotes[0])?;
        for s in &shapes {
            report
                .remote
                .add(s.name, measure(count(s, 3000), || far.ask(s))?);
        }
        for s in &shapes[..3] {
            report.polling.add(
                s.name,
                measure(n(3000), || {
                    far.send(s)?;
                    far.receive_polling(s)
                })?,
            );
        }
    }
    for s in &shapes[1..3] {
        for k in [1, 2, 4, 8, 16] {
            let calls = n(match k {
                1 | 2 | 4 => 1500,
                8 => 1000,
                _ => 600,
            });
            let mut mine = links(k, &local, remotes)?;
            report.fan.add(
                format!("serial_{}_k{k}", s.name),
                measure(calls, || {
                    for l in &mut mine {
                        l.ask(s)?;
                    }
                    Ok(())
                })?,
            );
            // One thread: every request is written, then every answer is read in order.
            report.fan.add(
                format!("scatter_{}_k{k}", s.name),
                measure(calls, || {
                    for l in &mut mine {
                        l.send(s)?;
                    }
                    for l in &mut mine {
                        l.receive(s)?;
                    }
                    Ok(())
                })?,
            );
            drop(mine);
            if k > 1 {
                // A thread for every connection but the first, which the caller runs, as the fan of the session peer does.
                let shared = Arc::new(shape(s.name, s.frame.len() - 8, s.answer));
                let works = links(k, &local, remotes)?
                    .into_iter()
                    .map(|mut l| {
                        let shared = shared.clone();
                        Box::new(move || l.ask(&shared)) as Work
                    })
                    .collect();
                let mut pool = Pool::start(works);
                report.fan.add(
                    format!("threads_{}_k{k}", s.name),
                    measure(calls, || pool.ask())?,
                );
                pool.stop();
            }
        }
    }
    for address in remotes {
        let mut quit = TcpStream::connect(address)?;
        quit.write_all(&QUIT.to_le_bytes())?;
        quit.write_all(&0u32.to_le_bytes())?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_echo_answers_every_shape_with_the_bytes_asked_for_and_the_statistics_are_ordered() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        std::thread::spawn(move || serve(listener));
        let mut link = Link::open(&address).unwrap();
        for (request, answer) in [(0, 0), (64, 64), (8_200, 3_080), (40_968, 15_368)] {
            let s = shape("t", request, answer);
            link.ask(&s).unwrap();
            assert_eq!(link.answer.len(), answer);
            link.send(&s).unwrap();
            link.receive_polling(&s).unwrap();
        }
        let stats = Stats::of(vec![5., 1., 3., 2., 4.]);
        assert_eq!((stats.n, stats.min, stats.p50), (5, 1., 3.));
        assert!(stats.p10 <= stats.p90 && stats.p90 <= stats.p99);
        assert_eq!(
            stats.render(),
            "{\"n\":5,\"min\":1.0,\"p10\":1.0,\"p50\":3.0,\"p90\":5.0,\"p99\":5.0,\"mean\":3.0}"
        );
    }

    #[test]
    fn a_pool_runs_the_work_of_every_thread_once_a_call_and_reports_a_failure() {
        let counter = Arc::new(AtomicU64::new(0));
        let works: Vec<Work> = (0..4)
            .map(|_| {
                let counter = counter.clone();
                Box::new(move || {
                    counter.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }) as Work
            })
            .collect();
        let mut pool = Pool::start(works);
        for round in 1..=5 {
            pool.ask().unwrap();
            assert_eq!(counter.load(Ordering::SeqCst), 4 * round);
        }
        pool.stop();
        let mut failing = Pool::start(vec![
            Box::new(|| Ok(())) as Work,
            Box::new(|| Err(ErrorKind::TimedOut.into())) as Work,
        ]);
        assert!(failing.ask().is_err());
        failing.stop();
    }

    #[test]
    fn a_whole_run_against_the_loopback_alone_reports_every_case_as_json() {
        let report = run(&[], 40).unwrap();
        assert_eq!(report.threads.0.len(), 5);
        assert_eq!(report.loopback.0.len(), 4);
        // Two shapes, five sizes of fan: serial and scatter for each, and the threads for the four larger.
        assert_eq!(report.fan.0.len(), 2 * (5 * 2 + 4));
        assert!(report.fan.0.iter().all(|(_, s)| s.p50 > 0. && s.n >= 40));
        let text = report.render();
        assert!(text.starts_with("{\"schema\":\"mesh-ask-floor-v1\""));
        assert!(text.contains("\"scatter_decode_k8\":{\"n\":"));
        assert_eq!(text.matches('{').count(), text.matches('}').count());
    }
}
