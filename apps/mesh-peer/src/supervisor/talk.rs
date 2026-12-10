//! ASKING THE RING FROM ANOTHER PC (roadmap R4, R1): a program asks the ring at its own PC's door (`door`); when node 0 of the ring in force is on another PC, the door passes the conversation to that PC's supervisor,
//! over TCP on the supervisors' port (the listener of the files, `copy::give`), and that supervisor passes it to its node 0, offering its own PC's key as its own door would.
//!
//! Both ends show that they hold the ring's secret (an HMAC over a random number from each end and the ring's number), and everything after that is sealed with AES-256-GCM under two keys of that connection alone, one
//! each way, made from the secret and the two random numbers; a frame is numbered by its place in the stream, so that one changed, cut, left out, reordered or sent again ends the connection.
//!
//! Who may ask: whoever holds the ring's secret (every PC of the ring, and those that only ask, `--guest`). What it does not do: hide that two PCs talk, when and how much; keep out a holder of the secret; protect what
//! was recorded once the secret is learnt (no ephemeral key exchange, as the ring's own links, R1).
use super::wire::Key;
use ring::aead;
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const MAGIC: &[u8; 4] = b"MST1";
/// The most a frame carries.
const FRAME: usize = 64 * 1024;
const TAG: usize = 16;
/// How long each side waits for the other while they show the secret.
const HANDSHAKE: Duration = Duration::from_secs(20);
const CONNECT: Duration = Duration::from_secs(2);

/// Where this PC's node 0 takes requests, while it is node 0 of ring `epoch` and takes them (none otherwise).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Here {
    pub epoch: u64,
    pub node: Option<SocketAddr>,
}

/// What a PC answers with when another asks its node 0: the key of the asking (made from the ring's secret), where node 0 is, and the PC's key node 0 takes requests with (none: it takes any).
pub struct Giver {
    pub key: Key,
    pub here: Arc<Mutex<Here>>,
    pub local_key: Option<String>,
}

fn fail(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

fn random() -> io::Result<[u8; 32]> {
    let mut out = [0; 32];
    getrandom::fill(&mut out).map_err(|e| io::Error::other(e.to_string()))?;
    Ok(out)
}

/// What only a holder of the secret can make, for `who` on this connection.
fn proof(key: &Key, who: &[u8], asker: &[u8; 32], giver: &[u8; 32], epoch: u64) -> ring::hmac::Tag {
    ring::hmac::sign(
        key.raw(),
        &[who, asker, giver, &epoch.to_le_bytes()].concat(),
    )
}

fn shown(
    key: &Key,
    who: &[u8],
    asker: &[u8; 32],
    giver: &[u8; 32],
    epoch: u64,
    tag: &[u8],
) -> bool {
    ring::hmac::verify(
        key.raw(),
        &[who, asker, giver, &epoch.to_le_bytes()].concat(),
        tag,
    )
    .is_ok()
}

/// The key of one way of one connection.
fn cipher(
    key: &Key,
    way: &[u8],
    asker: &[u8; 32],
    giver: &[u8; 32],
    epoch: u64,
) -> aead::LessSafeKey {
    let made = proof(key, way, asker, giver, epoch);
    aead::LessSafeKey::new(
        aead::UnboundKey::new(&aead::AES_256_GCM, made.as_ref()).expect("a 32-byte key"),
    )
}

const ASKER: &[u8] = b"asker";
const GIVER: &[u8] = b"giver";
const TO_GIVER: &[u8] = b"from the asker to the giver";
const TO_ASKER: &[u8] = b"from the giver to the asker";

fn nonce(count: u64) -> aead::Nonce {
    let mut n = [0; 12];
    n[4..].copy_from_slice(&count.to_le_bytes());
    aead::Nonce::assume_unique_for_key(n)
}

/// The half that sends: what is written is sealed a frame at a time, at `flush` or when a frame is full.
pub struct Sender {
    stream: TcpStream,
    key: aead::LessSafeKey,
    count: u64,
    plain: Vec<u8>,
}

impl Sender {
    fn send_frame(&mut self) -> io::Result<()> {
        let mut frame = std::mem::take(&mut self.plain);
        self.key
            .seal_in_place_append_tag(nonce(self.count), aead::Aad::empty(), &mut frame)
            .map_err(|_| fail("a frame could not be sealed"))?;
        self.count += 1;
        let mut out = Vec::with_capacity(4 + frame.len());
        out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        out.extend_from_slice(&frame);
        self.stream.write_all(&out)
    }
}

impl Write for Sender {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let n = bytes.len().min(FRAME - self.plain.len());
        self.plain.extend_from_slice(&bytes[..n]);
        if self.plain.len() == FRAME {
            self.send_frame()?;
        }
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        if !self.plain.is_empty() {
            self.send_frame()?;
        }
        self.stream.flush()
    }
}

/// The half that receives: frames opened in the order they were sealed. A clean end comes between two frames only.
pub struct Receiver {
    stream: TcpStream,
    key: aead::LessSafeKey,
    count: u64,
    plain: Vec<u8>,
    at: usize,
}

/// Fills `out`, or says that the other side ended before the first byte of it.
fn read_or_end(stream: &mut TcpStream, out: &mut [u8]) -> io::Result<bool> {
    let mut got = 0;
    while got < out.len() {
        match stream.read(&mut out[got..]) {
            Ok(0) if got == 0 => return Ok(false),
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

impl Read for Receiver {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        while self.at == self.plain.len() {
            let mut length = [0; 4];
            if !read_or_end(&mut self.stream, &mut length)? {
                return Ok(0);
            }
            let n = u32::from_le_bytes(length) as usize;
            if !(TAG..=FRAME + TAG).contains(&n) {
                return Err(fail("a frame of a length no sender makes"));
            }
            let mut sealed = vec![0; n];
            self.stream.read_exact(&mut sealed)?;
            let plain = self
                .key
                .open_in_place(nonce(self.count), aead::Aad::empty(), &mut sealed)
                .map_err(|_| {
                    fail(
                        "a frame that was changed, or not sealed for this place of this connection",
                    )
                })?
                .len();
            sealed.truncate(plain);
            self.count += 1;
            (self.plain, self.at) = (sealed, 0);
        }
        let n = out.len().min(self.plain.len() - self.at);
        out[..n].copy_from_slice(&self.plain[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

/// The word the giver sends first, sealed: its node 0 of the ring asked for takes requests, or not.
const TAKES: u8 = 1;
const NOT_HERE: u8 = 0;

/// A conversation with node 0 of ring `epoch`, through the supervisor at `at`: the halves to send and to receive by, and the connection itself (to end it). Refused (`ConnectionRefused`) when that PC's node is not node 0 of
/// that ring taking requests; an error when the other side does not hold the ring's secret.
pub fn open(at: SocketAddr, key: &Key, epoch: u64) -> io::Result<(Sender, Receiver, TcpStream)> {
    let mut stream = TcpStream::connect_timeout(&at, CONNECT)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(HANDSHAKE))?;
    stream.set_write_timeout(Some(HANDSHAKE))?;
    let asker = random()?;
    stream.write_all(&[MAGIC.as_slice(), &asker, &epoch.to_le_bytes()].concat())?;
    let mut answer = [0; 64];
    stream.read_exact(&mut answer)?;
    let giver: [u8; 32] = answer[..32].try_into().expect("32 bytes");
    if !shown(key, GIVER, &asker, &giver, epoch, &answer[32..]) {
        return Err(fail("the PC asked does not hold the ring's secret"));
    }
    stream.write_all(proof(key, ASKER, &asker, &giver, epoch).as_ref())?;
    let mut receiver = Receiver {
        stream: stream.try_clone()?,
        key: cipher(key, TO_ASKER, &asker, &giver, epoch),
        count: 0,
        plain: Vec::new(),
        at: 0,
    };
    let mut word = [0; 1];
    receiver.read_exact(&mut word)?;
    if word[0] != TAKES {
        return Err(io::Error::new(
            io::ErrorKind::ConnectionRefused,
            "node 0 of that ring does not take requests on that PC",
        ));
    }
    stream.set_read_timeout(None)?;
    stream.set_write_timeout(None)?;
    let sender = Sender {
        stream: stream.try_clone()?,
        key: cipher(key, TO_GIVER, &asker, &giver, epoch),
        count: 0,
        plain: Vec::new(),
    };
    Ok((sender, receiver, stream))
}

/// Answers a PC that asks this one's node 0 (its MAGIC read already): both show the secret, and if node 0 of the ring it names is here and takes requests, what each says is passed to the other until either ends.
pub fn answer(mut asker: TcpStream, giver: &Giver) -> io::Result<()> {
    asker.set_nodelay(true)?;
    asker.set_read_timeout(Some(HANDSHAKE))?;
    asker.set_write_timeout(Some(HANDSHAKE))?;
    let mut hello = [0; 40];
    asker.read_exact(&mut hello)?;
    let theirs: [u8; 32] = hello[..32].try_into().expect("32 bytes");
    let epoch = u64::from_le_bytes(hello[32..].try_into().expect("8 bytes"));
    let own = random()?;
    asker.write_all(
        &[
            own.as_slice(),
            proof(&giver.key, GIVER, &theirs, &own, epoch).as_ref(),
        ]
        .concat(),
    )?;
    let mut tag = [0; 32];
    asker.read_exact(&mut tag)?;
    if !shown(&giver.key, ASKER, &theirs, &own, epoch, &tag) {
        return Err(fail("asked without the ring's secret"));
    }
    let mut sender = Sender {
        stream: asker.try_clone()?,
        key: cipher(&giver.key, TO_ASKER, &theirs, &own, epoch),
        count: 0,
        plain: Vec::new(),
    };
    let at = {
        let here = giver.here.lock().expect("where node 0 is");
        here.node.filter(|_| here.epoch == epoch)
    };
    let Some(mut node) = at.and_then(|at| TcpStream::connect_timeout(&at, CONNECT).ok()) else {
        sender.write_all(&[NOT_HERE])?;
        return sender.flush();
    };
    node.set_nodelay(true)?;
    // node 0 takes requests only after this PC's key, as from this PC's own door; it answers that line with nothing
    if let Some(key) = &giver.local_key {
        writeln!(node, "{{\"key\":\"{key}\"}}")?;
    }
    sender.write_all(&[TAKES])?;
    sender.flush()?;
    asker.set_read_timeout(None)?;
    asker.set_write_timeout(None)?;
    let mut receiver = Receiver {
        stream: asker.try_clone()?,
        key: cipher(&giver.key, TO_GIVER, &theirs, &own, epoch),
        count: 0,
        plain: Vec::new(),
        at: 0,
    };
    let (mut to_node, node_end) = (node.try_clone()?, node.try_clone()?);
    // what the asker says goes to node 0 on a thread of its own; when the asker ends (or breaks a frame), node 0's connection ends with it
    let passing = std::thread::spawn(move || {
        let _ = io::copy(&mut receiver, &mut to_node);
        let _ = node_end.shutdown(Shutdown::Both);
    });
    let mut block = vec![0; FRAME];
    loop {
        let n = match node.read(&mut block) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        if sender
            .write_all(&block[..n])
            .and_then(|()| sender.flush())
            .is_err()
        {
            break;
        }
    }
    let _ = asker.shutdown(Shutdown::Both);
    let _ = node.shutdown(Shutdown::Both);
    let _ = passing.join();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    /// A node 0 that answers every line with the same line back, after a key it was told to want.
    fn echo_node(key: Option<&'static str>) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                std::thread::spawn(move || {
                    let mut out = stream.try_clone().unwrap();
                    let mut lines = BufReader::new(stream).lines().map_while(Result::ok);
                    if let Some(key) = key
                        && lines.next() != Some(format!("{{\"key\":\"{key}\"}}"))
                    {
                        let _ = writeln!(out, "{{\"error\":\"no key\"}}");
                        return;
                    }
                    for line in lines {
                        if writeln!(out, "{line}").is_err() {
                            return;
                        }
                    }
                });
            }
        });
        at
    }

    /// A supervisor's listener that answers askers only (the files' questions are `copy`'s).
    fn giver(secret: u8, here: Here, local_key: Option<&str>) -> (SocketAddr, Arc<Mutex<Here>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = listener.local_addr().unwrap();
        let shared = Arc::new(Mutex::new(here));
        let g = Arc::new(Giver {
            key: Key::new(&[secret; 32], "talk"),
            here: shared.clone(),
            local_key: local_key.map(str::to_string),
        });
        std::thread::spawn(move || {
            for mut peer in listener.incoming().flatten() {
                let g = g.clone();
                std::thread::spawn(move || {
                    let mut magic = [0; 4];
                    if peer.read_exact(&mut magic).is_ok() && &magic == MAGIC {
                        let _ = answer(peer, &g);
                    }
                });
            }
        });
        (at, shared)
    }

    fn line(from: &mut BufReader<Receiver>) -> String {
        let mut line = String::new();
        from.read_line(&mut line).unwrap();
        line
    }

    #[test]
    fn a_conversation_goes_to_node_zero_and_back_with_the_giver_s_key() {
        let node = echo_node(Some("feed"));
        let (at, _) = giver(
            1,
            Here {
                epoch: 7,
                node: Some(node),
            },
            Some("feed"),
        );
        let (mut send, receive, _) = open(at, &Key::new(&[1; 32], "talk"), 7).unwrap();
        let mut receive = BufReader::new(receive);
        writeln!(send, "{{\"append\":[1]}}").unwrap();
        send.flush().unwrap();
        assert_eq!(line(&mut receive), "{\"append\":[1]}\n");
        // a line longer than a frame arrives whole
        let long = format!("{{\"read\":[{}]}}", vec!["123456"; 40_000].join(","));
        writeln!(send, "{long}").unwrap();
        send.flush().unwrap();
        assert_eq!(line(&mut receive), format!("{long}\n"));
        // the asker ends: so does node 0's connection, and the giver's
        drop(send);
    }

    #[test]
    fn without_the_secret_or_with_another_ring_nothing_reaches_node_zero() {
        let node = echo_node(None);
        let (at, here) = giver(
            1,
            Here {
                epoch: 7,
                node: Some(node),
            },
            None,
        );
        // another secret: refused before anything is sealed
        assert!(
            open(at, &Key::new(&[2; 32], "talk"), 7)
                .err()
                .expect("refused")
                .to_string()
                .contains("does not hold the ring's secret")
        );
        // the key of another use of the same secret is another key
        assert!(open(at, &Key::new(&[1; 32], "copies"), 7).is_err());
        // another ring, or none here: told so
        assert_eq!(
            open(at, &Key::new(&[1; 32], "talk"), 8)
                .err()
                .expect("refused")
                .kind(),
            io::ErrorKind::ConnectionRefused
        );
        *here.lock().unwrap() = Here {
            epoch: 8,
            node: None,
        };
        assert_eq!(
            open(at, &Key::new(&[1; 32], "talk"), 8)
                .err()
                .expect("refused")
                .kind(),
            io::ErrorKind::ConnectionRefused
        );
        // an asker without the secret: the giver answers its greeting and then ends, having passed nothing
        let mut stream = TcpStream::connect(at).unwrap();
        stream
            .write_all(&[MAGIC.as_slice(), &[3; 32], &7_u64.to_le_bytes()].concat())
            .unwrap();
        let mut answer = [0; 64];
        stream.read_exact(&mut answer).unwrap();
        stream.write_all(&[0; 32]).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        assert!(matches!(stream.read(&mut [0; 1]), Ok(0) | Err(_)));
    }

    #[test]
    fn a_frame_changed_on_the_way_ends_the_conversation() {
        let key = Key::new(&[1; 32], "talk");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = listener.local_addr().unwrap();
        let (a, b) = ([4; 32], [5; 32]);
        let writer = std::thread::spawn(move || {
            let stream = TcpStream::connect(at).unwrap();
            let mut send = Sender {
                stream,
                key: cipher(&Key::new(&[1; 32], "talk"), TO_GIVER, &a, &b, 1),
                count: 0,
                plain: Vec::new(),
            };
            send.write_all(b"first\n").unwrap();
            send.flush().unwrap();
            send.write_all(b"second\n").unwrap();
            send.flush().unwrap();
        });
        let (mut taken, _) = listener.accept().unwrap();
        writer.join().unwrap();
        let mut bytes = Vec::new();
        taken.read_to_end(&mut bytes).unwrap();
        let reader = |bytes: Vec<u8>| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let at = listener.local_addr().unwrap();
            std::thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                s.write_all(&bytes).unwrap();
            });
            Receiver {
                stream: TcpStream::connect(at).unwrap(),
                key: cipher(&key, TO_GIVER, &a, &b, 1),
                count: 0,
                plain: Vec::new(),
                at: 0,
            }
        };
        let mut all = String::new();
        reader(bytes.clone()).read_to_string(&mut all).unwrap();
        assert_eq!(all, "first\nsecond\n");
        // one bit changed, the frames swapped, the first left out: refused
        let mut changed = bytes.clone();
        changed[6] ^= 1;
        assert!(reader(changed).read_to_string(&mut String::new()).is_err());
        let first = 4 + u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        let swapped = [&bytes[first..], &bytes[..first]].concat();
        assert!(reader(swapped).read_to_string(&mut String::new()).is_err());
        assert!(
            reader(bytes[first..].to_vec())
                .read_to_string(&mut String::new())
                .is_err()
        );
        // cut inside a frame: an error, not a clean end
        assert!(
            reader(bytes[..first + 3].to_vec())
                .read_to_string(&mut String::new())
                .is_err()
        );
    }
}
