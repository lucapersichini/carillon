// Does this machine hand out the Registered I/O function table at all, and to which kind of socket.
use std::ffi::c_void;
#[repr(C)]
struct GUID { d1: u32, d2: u16, d3: u16, d4: [u8; 8] }
#[link(name = "ws2_32")]
unsafe extern "system" {
    fn WSAStartup(version: u16, data: *mut u8) -> i32;
    fn WSASocketW(af: i32, kind: i32, protocol: i32, info: *mut c_void, group: u32, flags: u32) -> usize;
    fn WSAIoctl(s: usize, code: u32, input: *const c_void, input_len: u32, output: *mut c_void, output_len: u32, returned: *mut u32, overlapped: *mut c_void, routine: *mut c_void) -> i32;
    fn WSAGetLastError() -> i32;
    fn closesocket(s: usize) -> i32;
}
fn main() {
    unsafe {
        let mut d = [0_u8; 512];
        WSAStartup(0x0202, d.as_mut_ptr());
        let guid = GUID { d1: 0x8509e081, d2: 0x96dd, d3: 0x4005, d4: [0xb1, 0x65, 0x9e, 0x2e, 0xe8, 0xc3, 0x3f, 0xd3] };
        // control: the ordinary extension-function ioctl (AcceptEx) on a plain TCP socket, to see whether this call works at all here
        {
            let s = WSASocketW(2, 1, 6, std::ptr::null_mut(), 0, 0x1);
            let accept_ex = GUID { d1: 0xb5367df1, d2: 0xcbac, d3: 0x11cf, d4: [0x95, 0xca, 0x00, 0x80, 0x5f, 0x48, 0xa1, 0x92] };
            let mut ptr = 0_usize;
            let mut returned = 0_u32;
            let r = WSAIoctl(s, 0xC8000006, &accept_ex as *const _ as *const c_void, 16, &mut ptr as *mut usize as *mut c_void, 8, &mut returned, std::ptr::null_mut(), std::ptr::null_mut());
            println!("control (AcceptEx pointer, plain tcp): ioctl -> {r}, error {}, pointer {:x}", if r != 0 { WSAGetLastError() } else { 0 }, ptr);
            closesocket(s);
        }
        for (name, af, kind, proto, flags) in [("udp v4 registered+overlapped", 2, 2, 17, 0x101_u32), ("udp v4 registered only", 2, 2, 17, 0x100), ("udp v6 registered+overlapped", 23, 2, 17, 0x101), ("tcp v4 registered+overlapped", 2, 1, 6, 0x101), ("udp v4 overlapped only (should fail)", 2, 2, 17, 0x1)] {
            let s = WSASocketW(af, kind, proto, std::ptr::null_mut(), 0, flags);
            if s == usize::MAX { println!("{name}: socket failed {}", WSAGetLastError()); continue; }
            for size in [112_u32, 104, 8 + 13 * 8] {
                let mut raw = [0_usize; 14];
                raw[0] = size as usize;
                let mut returned = 0_u32;
                let r = WSAIoctl(s, 0xC8000024, &guid as *const _ as *const c_void, 16, raw.as_mut_ptr() as *mut c_void, size, &mut returned, std::ptr::null_mut(), std::ptr::null_mut());
                println!("{name}, table {size} bytes: ioctl -> {r}, error {}, returned {returned}, first pointers {:x} {:x}", if r != 0 { WSAGetLastError() } else { 0 }, raw[1], raw[4]);
            }
            closesocket(s);
        }
    }
}
