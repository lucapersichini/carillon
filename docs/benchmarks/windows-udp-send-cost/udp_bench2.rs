// Cheap calls on Windows and Linux, to see what part of a send is the network path and what is just entering the kernel.
//   udp_bench2 poll COUNT [CPU]      a non-blocking receive on a bound socket with nothing waiting (the "empty look" of the sums)
//   udp_bench2 syscall COUNT [CPU]   the cheapest kernel call that exists on the system (thread priority on Windows, getppid on Linux)
//   udp_bench2 nosendbuf SIZE COUNT [CPU]   loopback send with the socket's send buffer set to 0 (Windows: no copy into the buffer)
//   udp_bench2 sleepy SIZE COUNT [CPU]      loopback send, but the sender waits 200 us between sends (a cold path, as when sends are few)
use std::net::UdpSocket;
use std::time::{Duration, Instant};

#[cfg(windows)]
unsafe extern "system" {
    fn SetThreadAffinityMask(thread: *mut core::ffi::c_void, mask: usize) -> usize;
    fn GetCurrentThread() -> *mut core::ffi::c_void;
    fn GetThreadPriority(thread: *mut core::ffi::c_void) -> i32;
    fn setsockopt(s: usize, level: i32, name: i32, value: *const u8, len: i32) -> i32;
}
#[cfg(not(windows))]
unsafe extern "C" {
    fn getppid() -> i32;
}

fn pin(cpu: Option<usize>) {
    #[cfg(windows)]
    if let Some(cpu) = cpu {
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
    println!("{label}: median {:.2} us, p10 {:.2}, p90 {:.2}, mean {:.2} (of {n} calls)", times[n / 2], times[n / 10], times[n * 9 / 10], mean);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = a[1].as_str();
    let num = |i: usize| a[i].parse::<usize>().unwrap();
    match mode {
        "poll" => {
            let count = num(2);
            pin(a.get(3).map(|c| c.parse().unwrap()));
            let s = UdpSocket::bind("127.0.0.1:0").unwrap();
            s.set_nonblocking(true).unwrap();
            let mut buffer = vec![0_u8; 2000];
            let mut times = Vec::with_capacity(count);
            for _ in 0..2000 {
                let _ = s.recv_from(&mut buffer);
            }
            for _ in 0..count {
                let t = Instant::now();
                let _ = s.recv_from(&mut buffer);
                times.push(t.elapsed().as_secs_f64() * 1e6);
            }
            report("empty non-blocking receive", times);
        }
        "drain" => {
            // the receive side: 30 packets are sent to a socket in a batch, then the receive calls that take them out are timed (a call that has a packet waiting)
            let (size, rounds) = (num(2), num(3));
            pin(a.get(4).map(|c| c.parse().unwrap()));
            let receiver = UdpSocket::bind("127.0.0.1:0").unwrap();
            receiver.set_nonblocking(true).unwrap();
            let to = receiver.local_addr().unwrap();
            let sender = UdpSocket::bind("127.0.0.1:0").unwrap();
            sender.connect(to).unwrap();
            let payload = vec![0x5a_u8; size];
            let mut buffer = vec![0_u8; 70_000];
            let (mut takes, mut sends) = (Vec::new(), Vec::new());
            for round in 0..rounds + 50 {
                let t = Instant::now();
                for _ in 0..30 {
                    sender.send(&payload).unwrap();
                }
                let s = t.elapsed().as_secs_f64() * 1e6 / 30.0;
                std::thread::sleep(Duration::from_micros(300));
                for _ in 0..30 {
                    let t = Instant::now();
                    let got = receiver.recv(&mut buffer);
                    let e = t.elapsed().as_secs_f64() * 1e6;
                    if got.is_ok() && round >= 50 {
                        takes.push(e);
                    }
                }
                if round >= 50 {
                    sends.push(s);
                }
            }
            report(&format!("send, 30 in a row, per send"), sends);
            report(&format!("receive of a waiting packet {size} bytes"), takes);
        }
        "syscall" => {
            let count = num(2);
            pin(a.get(3).map(|c| c.parse().unwrap()));
            let mut times = Vec::with_capacity(count);
            let mut sink = 0_i64;
            for i in 0..(count + 2000) {
                let t = Instant::now();
                #[cfg(windows)]
                {
                    sink += unsafe { GetThreadPriority(GetCurrentThread()) } as i64;
                }
                #[cfg(not(windows))]
                {
                    sink += unsafe { getppid() } as i64;
                }
                let e = t.elapsed().as_secs_f64() * 1e6;
                if i >= 2000 {
                    times.push(e);
                }
            }
            report(&format!("cheapest kernel call (sink {sink})"), times);
        }
        "nosendbuf" | "sleepy" => {
            let (size, count) = (num(2), num(3));
            pin(a.get(4).map(|c| c.parse().unwrap()));
            let receiver = UdpSocket::bind("127.0.0.1:0").unwrap();
            receiver.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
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
            if mode == "nosendbuf" {
                #[cfg(windows)]
                {
                    use std::os::windows::io::AsRawSocket;
                    let zero = 0_i32.to_ne_bytes();
                    // SOL_SOCKET = 0xffff, SO_SNDBUF = 0x1001
                    let r = unsafe { setsockopt(sender.as_raw_socket() as usize, 0xffff, 0x1001, zero.as_ptr(), 4) };
                    println!("setsockopt SO_SNDBUF=0 -> {r}");
                }
            }
            sender.connect(to).unwrap();
            let payload = vec![0x5a_u8; size];
            let mut times = Vec::with_capacity(count);
            for _ in 0..2000 {
                sender.send(&payload).unwrap();
            }
            for _ in 0..count {
                if mode == "sleepy" {
                    let until = Instant::now() + Duration::from_micros(200);
                    while Instant::now() < until {
                        std::hint::spin_loop();
                    }
                }
                let t = Instant::now();
                sender.send(&payload).unwrap();
                times.push(t.elapsed().as_secs_f64() * 1e6);
            }
            let got = reader.join().unwrap();
            report(&format!("{mode} {size} bytes, read {got}"), times);
        }
        _ => panic!("mode"),
    }
}
