// What a UDP send call costs, by path: the loopback (a receiver drains it), or another address (nothing listens). Usage:
//   udp_bench loop SIZE COUNT [CPU]      the loopback, a connected socket and a thread that reads
//   udp_bench to ADDR:PORT SIZE COUNT [CPU]   an unconnected socket sending to ADDR:PORT
use std::net::UdpSocket;
use std::time::Instant;

#[cfg(windows)]
unsafe extern "system" {
    fn SetThreadAffinityMask(thread: *mut core::ffi::c_void, mask: usize) -> usize;
    fn GetCurrentThread() -> *mut core::ffi::c_void;
}

fn pin(cpu: Option<usize>) {
    #[cfg(windows)]
    if let Some(cpu) = cpu {
        // SAFETY: the pseudo-handle of this thread and a mask, both by value.
        let before = unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu) };
        if before == 0 {
            eprintln!("could not pin to cpu {cpu}");
        }
    }
    #[cfg(not(windows))]
    let _ = cpu;
}

fn report(label: &str, mut times: Vec<f64>) {
    times.sort_by(f64::total_cmp);
    let n = times.len();
    let mean = times.iter().sum::<f64>() / n as f64;
    println!("{label}: median {:.1} us, p10 {:.1}, p90 {:.1}, mean {:.1} (of {n} calls)", times[n / 2], times[n / 10], times[n * 9 / 10], mean);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = a[1].as_str();
    let (size, count, cpu, target) = match mode {
        "loop" => (a[2].parse::<usize>().unwrap(), a[3].parse::<usize>().unwrap(), a.get(4).map(|c| c.parse::<usize>().unwrap()), None),
        _ => (a[3].parse::<usize>().unwrap(), a[4].parse::<usize>().unwrap(), a.get(5).map(|c| c.parse::<usize>().unwrap()), Some(a[2].clone())),
    };
    pin(cpu);
    let payload = vec![0x5a_u8; size];
    let mut times = Vec::with_capacity(count);
    match target {
        None => {
            let receiver = UdpSocket::bind("127.0.0.1:0").unwrap();
            receiver.set_read_timeout(Some(std::time::Duration::from_millis(200))).unwrap();
            let to = receiver.local_addr().unwrap();
            let reader = std::thread::spawn(move || {
                let mut buffer = vec![0_u8; 70_000];
                let mut got = 0_u64;
                while receiver.recv(&mut buffer).is_ok() {
                    got += 1;
                }
                got
            });
            let sender = UdpSocket::bind("127.0.0.1:0").unwrap();
            sender.connect(to).unwrap();
            for _ in 0..2000 {
                sender.send(&payload).unwrap();
            }
            for _ in 0..count {
                let t = Instant::now();
                sender.send(&payload).unwrap();
                times.push(t.elapsed().as_secs_f64() * 1e6);
            }
            let got = reader.join().unwrap();
            report(&format!("loopback {size} bytes, cpu {cpu:?}, read {got}"), times);
        }
        Some(addr) => {
            let sender = UdpSocket::bind("0.0.0.0:0").unwrap();
            for _ in 0..2000 {
                let _ = sender.send_to(&payload, &addr);
            }
            for _ in 0..count {
                let t = Instant::now();
                let _ = sender.send_to(&payload, &addr);
                times.push(t.elapsed().as_secs_f64() * 1e6);
            }
            report(&format!("to {addr} {size} bytes, cpu {cpu:?}"), times);
        }
    }
}
