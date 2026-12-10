//! The lines a node of a ring says, written by a thread of their own (PERF-350).
//!
//! The thread that works a node's share also serves its links. A line it wrote itself held it while the write waited, and a write to a log file can wait: on a Windows PC that had just written gigabytes of files, a
//! write of 100 bytes took up to 89 s, and after 10 s of a node's silence the others end the ring (the failures of PERF-349). Here saying a line only hands it over.
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Sender, SyncSender, TrySendError, channel, sync_channel};
use std::time::{Duration, Instant};

/// Lines that may wait to be written; what is said on top of them is dropped, and counted.
const WAITING: usize = 4096;

enum Said {
    Out(String),
    Err(String),
    /// Answered when everything said before it has been written.
    Flush(Sender<()>),
}

/// Two outputs (a program's standard output and error) written in the order the lines were said, by one thread.
pub struct Lines {
    to: SyncSender<Said>,
    dropped: Arc<AtomicUsize>,
}

fn write(to: &mut impl Write, text: &str) {
    // a line that cannot be written is gone: there is nowhere to say so
    let _ = writeln!(to, "{text}").and_then(|()| to.flush());
}

impl Lines {
    pub fn new(
        mut out: impl Write + Send + 'static,
        mut err: impl Write + Send + 'static,
    ) -> std::io::Result<Self> {
        let (to, said) = sync_channel(WAITING);
        let dropped = Arc::new(AtomicUsize::new(0));
        let lost = Arc::clone(&dropped);
        std::thread::Builder::new()
            .name("lines".into())
            .spawn(move || {
                for line in said {
                    let lost = lost.swap(0, Relaxed);
                    if lost > 0 {
                        write(
                            &mut err,
                            &format!("{lost} lines were dropped while a write waited"),
                        );
                    }
                    match line {
                        Said::Out(text) => write(&mut out, &text),
                        Said::Err(text) => write(&mut err, &text),
                        Said::Flush(answer) => drop(answer.send(())),
                    }
                }
            })?;
        Ok(Self { to, dropped })
    }

    /// Says a line for the standard output. Never waits.
    pub fn out(&self, text: String) {
        self.say(Said::Out(text));
    }

    /// Says a line for the standard error. Never waits.
    pub fn err(&self, text: String) {
        self.say(Said::Err(text));
    }

    fn say(&self, line: Said) {
        if self.to.try_send(line).is_err() {
            self.dropped.fetch_add(1, Relaxed);
        }
    }

    /// Waits until everything said so far has been written, at most `patience`; `false` if it has not. For the end of a program, which would otherwise end with lines still waiting.
    pub fn flush(&self, patience: Duration) -> bool {
        let started = Instant::now();
        let (answer, answered) = channel();
        let mut marker = Said::Flush(answer);
        loop {
            match self.to.try_send(marker) {
                Ok(()) => break,
                Err(TrySendError::Full(back)) if started.elapsed() < patience => {
                    marker = back;
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(_) => return false,
            }
        }
        answered
            .recv_timeout(patience.saturating_sub(started.elapsed()))
            .is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Condvar, Mutex};

    /// An output that takes nothing until it is opened, as a log on a disk that is busy.
    #[derive(Clone, Default)]
    struct Stuck {
        open: Arc<(Mutex<bool>, Condvar)>,
        written: Arc<Mutex<Vec<u8>>>,
    }

    impl Stuck {
        fn open(&self) {
            *self.open.0.lock().unwrap() = true;
            self.open.1.notify_all();
        }

        fn lines(&self) -> Vec<String> {
            String::from_utf8(self.written.lock().unwrap().clone())
                .unwrap()
                .lines()
                .map(String::from)
                .collect()
        }
    }

    impl Write for Stuck {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let mut open = self.open.0.lock().unwrap();
            while !*open {
                open = self.open.1.wait(open).unwrap();
            }
            self.written.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn saying_a_line_never_waits_for_an_output_that_does() {
        let log = Stuck::default();
        let lines = Lines::new(log.clone(), log.clone()).unwrap();
        // were any of these to wait for the log, the test would never reach its opening
        for i in 0..100 {
            lines.out(format!("line {i}"));
        }
        lines.err("the last".into());
        assert!(
            !lines.flush(Duration::from_millis(50)),
            "nothing can have been written yet"
        );
        assert!(log.lines().is_empty());
        log.open();
        assert!(lines.flush(Duration::from_secs(30)));
        let said = log.lines();
        assert_eq!(said.len(), 101);
        assert!(
            said[..100]
                .iter()
                .enumerate()
                .all(|(i, line)| *line == format!("line {i}"))
        );
        assert_eq!(said[100], "the last");
    }

    #[test]
    fn what_cannot_wait_any_longer_is_dropped_and_counted() {
        let log = Stuck::default();
        let lines = Lines::new(log.clone(), log.clone()).unwrap();
        let said = WAITING + 100;
        for i in 0..said {
            lines.out(format!("line {i}"));
        }
        assert!(
            !lines.flush(Duration::from_millis(50)),
            "the lines wait and there is no room for the marker"
        );
        log.open();
        assert!(lines.flush(Duration::from_secs(30)));
        let written = log.lines();
        let kept = written
            .iter()
            .filter(|line| line.starts_with("line "))
            .count();
        let dropped: usize = written
            .iter()
            .filter_map(|line| line.strip_suffix(" lines were dropped while a write waited"))
            .map(|n| n.parse::<usize>().unwrap())
            .sum();
        assert_eq!(kept + dropped, said);
        assert!(kept >= WAITING && dropped > 0);
    }
}
