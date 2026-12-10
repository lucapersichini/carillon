//! Opt-in Windows provider. No prompts, tensor values, expert or peer identities.
use mesh_protocol::Message;
use std::io;
pub const PROVIDER_ID: &str = "91e04e56-ee7a-4204-9724-442563e0a509";
pub const MAX_SAMPLE_EVERY: u64 = 1_000_000;

/// Global options precede the command; all other command parsing stays unchanged.
pub fn parse_cli(args: Vec<String>) -> io::Result<(Vec<String>, Option<u64>)> {
    let mut index = 0;
    let mut enabled = false;
    let mut sample = None;
    while let Some(arg) = args.get(index) {
        match arg.as_str() {
            "--etw" if !enabled => enabled = true,
            "--etw-sample-every" if sample.is_none() => {
                index += 1;
                let n = args
                    .get(index)
                    .and_then(|s| s.parse::<u64>().ok())
                    .filter(|n| (1..=MAX_SAMPLE_EVERY).contains(n))
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "--etw-sample-every requires 1..1000000",
                        )
                    })?;
                sample = Some(n);
            }
            "--etw" | "--etw-sample-every" => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "duplicate ETW option",
                ));
            }
            _ => break,
        }
        index += 1;
    }
    if sample.is_some() && !enabled {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "sampling requires --etw",
        ));
    }
    Ok((
        args.into_iter().skip(index).collect(),
        enabled.then_some(sample.unwrap_or(16)),
    ))
}

#[cfg(all(windows, feature = "windows-etw"))]
mod implementation {
    use super::*;
    use std::{
        sync::atomic::{AtomicBool, AtomicU64, Ordering},
        time::Instant,
    };
    use tracelogging as tlg;
    tlg::define_provider!(
        PROVIDER,
        "MeshMoE.Runtime",
        id("91e04e56-ee7a-4204-9724-442563e0a509")
    );
    static OWNED: AtomicBool = AtomicBool::new(false);
    static ACTIVE: AtomicBool = AtomicBool::new(false);
    static EVERY: AtomicU64 = AtomicU64::new(16);
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    // Independent streams avoid selecting only Ping in a periodic RPC sequence.
    static CANDIDATES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    static SAMPLED: AtomicU64 = AtomicU64::new(0);
    static ERRORS: AtomicU64 = AtomicU64::new(0);
    pub struct EtwGuard {
        _private: (),
    }
    impl EtwGuard {
        /// Register once per process. A controller must independently enable events.
        /// # Safety
        /// Keep the guard alive while using the provider and drop it before DLL
        /// unload. This runtime's CLI is an EXE whose module remains loaded.
        pub unsafe fn start(every: u64) -> io::Result<Self> {
            if !(1..=MAX_SAMPLE_EVERY).contains(&every) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid sample interval",
                ));
            }
            if OWNED
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "ETW already registered",
                ));
            }
            // SAFETY: caller promises module lifetime; provider static remains live
            // until this guard unregisters. Duplicate registrations are excluded.
            let code = unsafe { PROVIDER.register() };
            if code != 0 {
                OWNED.store(false, Ordering::Release);
                return Err(io::Error::from_raw_os_error(code as i32));
            }
            EVERY.store(every, Ordering::Relaxed);
            ACTIVE.store(true, Ordering::Release);
            Ok(Self { _private: () })
        }
        pub fn stats(&self) -> (u64, u64) {
            (
                SAMPLED.load(Ordering::Relaxed),
                ERRORS.load(Ordering::Relaxed),
            )
        }
    }
    impl Drop for EtwGuard {
        fn drop(&mut self) {
            ACTIVE.store(false, Ordering::Release);
            PROVIDER.unregister();
            OWNED.store(false, Ordering::Release);
        }
    }
    pub struct RequestTrace {
        id: u64,
        request: u64,
        operation: u8,
        elements: u64,
        experts: u32,
        start: Instant,
    }
    pub struct ExpertTrace {
        id: u64,
        ordinal: u32,
        start: Instant,
    }
    fn record(code: u32) {
        if code != 0 {
            ERRORS.fetch_add(1, Ordering::Relaxed);
        }
    }
    impl RequestTrace {
        pub fn begin(message: &Message) -> Option<Self> {
            if !ACTIVE.load(Ordering::Acquire) || !PROVIDER.enabled(tlg::Level::Informational, 3) {
                return None;
            }
            let (operation, elements, experts) = match message {
                Message::Execute { input, .. } => (1, input.len() as u64, 1),
                Message::ExecuteBatch { input, experts, .. } => (
                    8,
                    input.len() as u64,
                    experts.len().min(u32::MAX as usize) as u32,
                ),
                Message::Ping { .. } => (4, 0, 0),
                Message::Describe { .. } => (6, 0, 0),
                _ => (0, 0, 0),
            };
            let bucket = match operation {
                1 => 0,
                8 => 1,
                4 => 2,
                6 => 3,
                _ => 4,
            };
            let candidate = CANDIDATES[bucket]
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                .ok()?;
            if candidate % EVERY.load(Ordering::Relaxed) != 0 {
                return None;
            }
            let sequence = SEQUENCE
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                .ok()?;
            SAMPLED.fetch_add(1, Ordering::Relaxed);
            Some(Self {
                id: sequence + 1,
                request: message.request_id(),
                operation,
                elements,
                experts,
                start: Instant::now(),
            })
        }
        pub fn expert(&self, ordinal: u32) -> Option<ExpertTrace> {
            (ACTIVE.load(Ordering::Acquire) && PROVIDER.enabled(tlg::Level::Informational, 2)).then(
                || ExpertTrace {
                    id: self.id,
                    ordinal,
                    start: Instant::now(),
                },
            )
        }
        pub fn finish(self, reply: &Message) {
            if !ACTIVE.load(Ordering::Acquire) {
                return;
            }
            let elapsed = self.start.elapsed().as_secs_f64() * 1e6;
            let status = match reply {
                Message::Failure { code, .. } => *code,
                _ => 0,
            };
            record(tlg::write_event!(
                PROVIDER,
                "RequestCompleted",
                level(Informational),
                keyword(1),
                u64("TraceId", &self.id),
                u64("RequestId", &self.request),
                u8("Operation", &self.operation),
                u64("InputElements", &self.elements),
                u32("ExpertCount", &self.experts),
                f64("ElapsedUs", &elapsed),
                u32("StatusCode", &status)
            ));
        }
    }
    impl ExpertTrace {
        pub fn finish(self, success: bool) {
            if !ACTIVE.load(Ordering::Acquire) {
                return;
            }
            let elapsed = self.start.elapsed().as_secs_f64() * 1e6;
            record(tlg::write_event!(
                PROVIDER,
                "ExpertCompleted",
                level(Informational),
                keyword(2),
                u64("TraceId", &self.id),
                u32("Ordinal", &self.ordinal),
                f64("ElapsedUs", &elapsed),
                bool8("Success", &success)
            ));
        }
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn guard_excludes_duplicates_and_allows_reregistration() {
            // SAFETY: unit tests are an EXE; all guards drop before return.
            unsafe {
                assert!(EtwGuard::start(0).is_err());
                let guard = EtwGuard::start(16).unwrap();
                assert!(EtwGuard::start(1).is_err());
                drop(guard);
                drop(EtwGuard::start(1).unwrap());
            }
        }
    }
}
#[cfg(not(all(windows, feature = "windows-etw")))]
mod implementation {
    use super::*;
    pub struct EtwGuard {
        _private: (),
    }
    impl EtwGuard {
        /// # Safety
        /// Same lifetime contract as the Windows implementation; unavailable here.
        pub unsafe fn start(_: u64) -> io::Result<Self> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "ETW requires Windows and --features windows-etw",
            ))
        }
        pub fn stats(&self) -> (u64, u64) {
            (0, 0)
        }
    }
    pub struct RequestTrace;
    pub struct ExpertTrace;
    impl RequestTrace {
        #[inline]
        pub fn begin(_: &Message) -> Option<Self> {
            None
        }
        #[inline]
        pub fn expert(&self, _: u32) -> Option<ExpertTrace> {
            None
        }
        #[inline]
        pub fn finish(self, _: &Message) {}
    }
    impl ExpertTrace {
        #[inline]
        pub fn finish(self, _: bool) {}
    }
}
pub use implementation::{EtwGuard, RequestTrace};

#[cfg(test)]
mod tests {
    use super::*;
    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| s.to_string()).collect()
    }
    #[test]
    fn global_options_validate_before_command_dispatch() {
        for values in [
            vec!["--etw", "--etw"],
            vec!["--etw-sample-every", "2"],
            vec!["--etw", "--etw-sample-every", "0"],
            vec!["--etw", "--etw-sample-every", "1000001"],
            vec!["--etw", "--etw-sample-every"],
            vec![
                "--etw",
                "--etw-sample-every",
                "2",
                "--etw-sample-every",
                "3",
            ],
        ] {
            assert!(parse_cli(args(&values)).is_err());
        }
        assert_eq!(
            parse_cli(args(&["--etw", "serve", "127.0.0.1:0"])).unwrap(),
            (args(&["serve", "127.0.0.1:0"]), Some(16))
        );
        assert_eq!(
            parse_cli(args(&["--etw-sample-every", "8", "--etw", "--help"])).unwrap(),
            (args(&["--help"]), Some(8))
        );
        assert_eq!(
            parse_cli(args(&["serve", "--persistent"])).unwrap(),
            (args(&["serve", "--persistent"]), None)
        );
    }
}
