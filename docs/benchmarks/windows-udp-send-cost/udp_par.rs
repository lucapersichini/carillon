// Do sends add up one after the other, or can several threads send at the same time (one socket each, as 3 partners = 3 sockets)?
//   udp_par SIZE ROUNDS THREADS CPUS(comma list, one per thread, the main thread uses the first) [IDLE_US: the main thread spins this long before each round (default 150, asleep)]
// A round = every thread sends ONE packet to its own receiver; the wall time of the round is measured from the main thread (hand-over by spinning on an atomic).
use std::net::UdpSocket;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(windows)]
unsafe extern "system" {
    fn SetThreadAffinityMask(thread: *mut core::ffi::c_void, mask: usize) -> usize;
    fn GetCurrentThread() -> *mut core::ffi::c_void;
}
fn pin(cpu: usize) {
    #[cfg(windows)]
    unsafe {
        SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu);
    }
    #[cfg(not(windows))]
    let _ = cpu;
}
fn report(label: &str, mut t: Vec<f64>) {
    t.sort_by(f64::total_cmp);
    let n = t.len();
    println!("{label}: median {:.1} us, p10 {:.1}, p90 {:.1}, mean {:.1} (of {n} rounds)", t[n / 2], t[n / 10], t[n * 9 / 10], t.iter().sum::<f64>() / n as f64);
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let size: usize = a[1].parse().unwrap();
    let rounds: usize = a[2].parse().unwrap();
    let threads: usize = a[3].parse().unwrap();
    let cpus: Vec<usize> = a[4].split(',').map(|c| c.parse().unwrap()).collect();
    let idle_us: u64 = a.get(5).map(|x| x.parse().unwrap()).unwrap_or(150);
    let payload = vec![0x5a_u8; size];
    // receivers, drained
    let mut to = Vec::new();
    let mut drains = Vec::new();
    for _ in 0..threads {
        let r = UdpSocket::bind("127.0.0.1:0").unwrap();
        r.set_read_timeout(Some(Duration::from_millis(300))).unwrap();
        to.push(r.local_addr().unwrap());
        drains.push(std::thread::spawn(move || {
            let mut b = vec![0_u8; 70_000];
            let mut n = 0_u64;
            while r.recv(&mut b).is_ok() {
                n += 1;
            }
            n
        }));
    }
    // sequential: one thread, all sends one after the other (one socket)
    pin(cpus[0]);
    let one = UdpSocket::bind("127.0.0.1:0").unwrap();
    let mut t = Vec::new();
    for r in 0..rounds + 300 {
        let s = Instant::now();
        for dest in &to {
            one.send_to(&payload, dest).unwrap();
        }
        if r >= 300 {
            t.push(s.elapsed().as_secs_f64() * 1e6);
        }
    }
    report(&format!("{threads} sends one after the other, one thread"), t);
    // parallel: one worker thread per destination spinning, own socket
    let go = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicU64::new(0));
    let mut workers = Vec::new();
    for i in 1..threads {
        let (go, done, payload, dest) = (go.clone(), done.clone(), payload.clone(), to[i]);
        let cpu = cpus[i % cpus.len()];
        workers.push(std::thread::spawn(move || {
            pin(cpu);
            let s = UdpSocket::bind("127.0.0.1:0").unwrap();
            let mut seen = 0_u64;
            loop {
                let g = go.load(Ordering::Acquire);
                if g == seen {
                    std::hint::spin_loop();
                    continue;
                }
                if g == u64::MAX {
                    return;
                }
                seen = g;
                s.send_to(&payload, dest).unwrap();
                done.fetch_add(1, Ordering::AcqRel);
            }
        }));
    }
    let mine = UdpSocket::bind("127.0.0.1:0").unwrap();
    let mut t = Vec::new();
    for r in 0..rounds + 300 {
        if a.get(5).is_some() {
            let until = Instant::now() + Duration::from_micros(idle_us);
            while Instant::now() < until {
                std::hint::spin_loop();
            }
        } else {
            std::thread::sleep(Duration::from_micros(150)); // the workers are idle between rounds, as between sums
        }
        done.store(0, Ordering::Release);
        let s = Instant::now();
        go.fetch_add(1, Ordering::AcqRel);
        mine.send_to(&payload, to[0]).unwrap();
        while done.load(Ordering::Acquire) < (threads as u64 - 1) {
            std::hint::spin_loop();
        }
        if r >= 300 {
            t.push(s.elapsed().as_secs_f64() * 1e6);
        }
    }
    report(&format!("{threads} sends at the same time, {threads} threads (own socket each)"), t);
    go.store(u64::MAX, Ordering::Release);
    for w in workers {
        w.join().unwrap();
    }
    std::thread::sleep(Duration::from_millis(400));
    for d in drains {
        let _ = d.join();
    }
}
