// Windows only. Which layer of the send path charges the time: the socket layer (afd), or the network stack and what is hooked in it?
//   udp_bench3 unix SIZE COUNT [CPU]    a stream socket on a file path (AF_UNIX): the socket layer only, no network stack
//   udp_bench3 tcp  SIZE COUNT [CPU]    a TCP connection on the loopback, no delay
//   udp_bench3 udp4 SIZE COUNT [CPU]    UDP on the loopback, IPv4 (as before), with the time split into kernel and user
//   udp_bench3 udp6 SIZE COUNT [CPU]    UDP on the loopback, IPv6
#![allow(non_camel_case_types)]
use std::ffi::c_void;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::time::{Duration, Instant};

type SOCKET = usize;

#[link(name = "ws2_32")]
unsafe extern "system" {
    fn WSAStartup(version: u16, data: *mut u8) -> i32;
    fn WSASocketW(af: i32, kind: i32, protocol: i32, info: *mut c_void, group: u32, flags: u32) -> SOCKET;
    fn bind(s: SOCKET, name: *const u8, len: i32) -> i32;
    fn listen(s: SOCKET, backlog: i32) -> i32;
    fn connect(s: SOCKET, name: *const u8, len: i32) -> i32;
    fn accept(s: SOCKET, addr: *mut u8, len: *mut i32) -> SOCKET;
    fn send(s: SOCKET, buf: *const u8, len: i32, flags: i32) -> i32;
    fn recv(s: SOCKET, buf: *mut u8, len: i32, flags: i32) -> i32;
    fn closesocket(s: SOCKET) -> i32;
    fn WSAGetLastError() -> i32;
}
#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize;
    fn GetCurrentThread() -> *mut c_void;
    fn GetThreadTimes(thread: *mut c_void, creation: *mut u64, exit: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
}

fn pin(cpu: Option<usize>) {
    if let Some(cpu) = cpu {
        unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu) };
    }
}
fn times() -> (f64, f64) {
    let (mut c, mut e, mut k, mut u) = (0_u64, 0_u64, 0_u64, 0_u64);
    unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) };
    (k as f64 / 10.0, u as f64 / 10.0) // 100 ns units -> us
}
fn report(label: &str, mut t: Vec<f64>, kernel_user: Option<(f64, f64, usize)>) {
    t.sort_by(f64::total_cmp);
    let n = t.len();
    print!("{label}: median {:.2} us, p10 {:.2}, p90 {:.2}, mean {:.2} (of {n} calls)", t[n / 2], t[n / 10], t[n * 9 / 10], t.iter().sum::<f64>() / n as f64);
    if let Some((k, u, calls)) = kernel_user {
        print!("; thread time a call: kernel {:.2} us, user {:.2} us", k / calls as f64, u / calls as f64);
    }
    println!();
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = a[1].as_str();
    let size: usize = a[2].parse().unwrap();
    let count: usize = a[3].parse().unwrap();
    pin(a.get(4).map(|c| c.parse().unwrap()));
    let payload = vec![0x5a_u8; size];
    let mut t = Vec::with_capacity(count);
    match mode {
        "unix" => unsafe {
            let mut d = [0_u8; 512];
            WSAStartup(0x0202, d.as_mut_ptr());
            let path = b"bench3.sock\0";
            let _ = std::fs::remove_file("bench3.sock");
            let mut addr = [0_u8; 110];
            addr[0] = 1; // AF_UNIX
            addr[2..2 + path.len()].copy_from_slice(path);
            let s = WSASocketW(1, 1, 0, std::ptr::null_mut(), 0, 0);
            assert!(s != usize::MAX, "socket {}", WSAGetLastError());
            assert_eq!(bind(s, addr.as_ptr(), 110), 0, "bind {}", WSAGetLastError());
            assert_eq!(listen(s, 1), 0);
            let c = WSASocketW(1, 1, 0, std::ptr::null_mut(), 0, 0);
            assert_eq!(connect(c, addr.as_ptr(), 110), 0, "connect {}", WSAGetLastError());
            let accepted = accept(s, std::ptr::null_mut(), std::ptr::null_mut());
            assert!(accepted != usize::MAX);
            let reader = std::thread::spawn(move || {
                let mut b = vec![0_u8; 65536];
                let mut total = 0_u64;
                loop {
                    let n = recv(accepted, b.as_mut_ptr(), 65536, 0);
                    if n <= 0 {
                        return total;
                    }
                    total += n as u64;
                }
            });
            for _ in 0..2000 {
                send(c, payload.as_ptr(), size as i32, 0);
            }
            let k0 = times();
            for _ in 0..count {
                let s0 = Instant::now();
                let n = send(c, payload.as_ptr(), size as i32, 0);
                assert_eq!(n as usize, size);
                t.push(s0.elapsed().as_secs_f64() * 1e6);
            }
            let k1 = times();
            closesocket(c);
            let got = reader.join().unwrap();
            let _ = (closesocket(s), closesocket(accepted));
            report(&format!("AF_UNIX stream send {size} bytes (read {got})"), t, Some((k1.0 - k0.0, k1.1 - k0.1, count)));
        },
        "tcp" => {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = l.local_addr().unwrap();
            let mut c = TcpStream::connect(addr).unwrap();
            c.set_nodelay(true).unwrap();
            let (mut srv, _) = l.accept().unwrap();
            let reader = std::thread::spawn(move || {
                let mut b = vec![0_u8; 65536];
                let mut total = 0_u64;
                while let Ok(n) = srv.read(&mut b) {
                    if n == 0 {
                        break;
                    }
                    total += n as u64;
                }
                total
            });
            for _ in 0..2000 {
                c.write_all(&payload).unwrap();
            }
            let k0 = times();
            for _ in 0..count {
                let s0 = Instant::now();
                c.write_all(&payload).unwrap();
                t.push(s0.elapsed().as_secs_f64() * 1e6);
            }
            let k1 = times();
            drop(c);
            let got = reader.join().unwrap();
            report(&format!("TCP loopback send {size} bytes (read {got})"), t, Some((k1.0 - k0.0, k1.1 - k0.1, count)));
        }
        "udp4" | "udp6" => {
            let (bind_to, v6) = if mode == "udp4" { ("127.0.0.1:0", false) } else { ("[::1]:0", true) };
            let r = UdpSocket::bind(bind_to).unwrap();
            r.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
            let to = r.local_addr().unwrap();
            let reader = std::thread::spawn(move || {
                let mut b = vec![0_u8; 70_000];
                let mut n = 0_u64;
                while r.recv(&mut b).is_ok() {
                    n += 1;
                }
                n
            });
            let s = UdpSocket::bind(if v6 { "[::1]:0" } else { "127.0.0.1:0" }).unwrap();
            s.connect(to).unwrap();
            for _ in 0..2000 {
                s.send(&payload).unwrap();
            }
            let k0 = times();
            for _ in 0..count {
                let s0 = Instant::now();
                s.send(&payload).unwrap();
                t.push(s0.elapsed().as_secs_f64() * 1e6);
            }
            let k1 = times();
            let got = reader.join().unwrap();
            report(&format!("UDP loopback {} send {size} bytes (read {got})", if v6 { "IPv6" } else { "IPv4" }), t, Some((k1.0 - k0.0, k1.1 - k0.1, count)));
        }
        _ => panic!("mode"),
    }
}
