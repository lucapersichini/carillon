//! A node file asked of another PC's supervisor, over TCP. Both ends show they have the ring's secret (the one asking in its question, the one giving in the check at the end), and the file takes its name only when
//! it arrived whole, from a holder of the secret, unchanged on the way. Weights are not hidden on the way (they are the public model's). A PC gives only a file it found sound (`seal`: its contents are what its seal says),
//! says at the end whether what it read out was still what the seal says (a file that went bad since it was found sound is read out damaged, and says so), and the receiver seals what arrived with the digest it computed.
use super::files::{self, Model};
use super::manifest::{self, Entry};
use super::plan::FILES;
use super::seal::{self, Seal, Seals};
use super::talk;
use super::wire::Key;
use sha2::{Digest, Sha256};
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const MAGIC: &[u8; 4] = b"MSC2";
const BLOCK: usize = 1 << 20;
/// The files a PC gives out at once, and the questions it answers at once (a question beyond these is closed unread).
const GIVING: usize = 2;
const ANSWERING: usize = 32;
/// The conversations passed to this PC's node 0 from other PCs at once (each program asks on a few: 16 PCs of 5 each are 80).
const TALKS: usize = 256;
/// The first byte of the answer to a question: the file is not held, it follows, or others are being given to now.
const NOT_HELD: u8 = 0;
const GIVEN: u8 = 1;
const BUSY: u8 = 2;
/// The longest a file may say it is.
const LONGEST_FILE: u64 = 64 << 30;
const SILENCE: Duration = Duration::from_secs(120);

fn fail(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

fn random<const N: usize>() -> io::Result<[u8; N]> {
    let mut out = [0; N];
    getrandom::fill(&mut out).map_err(|e| io::Error::other(e.to_string()))?;
    Ok(out)
}

fn question(nonces: &[u8], file: u8) -> Vec<u8> {
    [b"ask".as_slice(), nonces, &[file]].concat()
}

/// What the giver signs at the end: the file, its length, the digest of what it read out, and whether that is what its seal says (`intact`: 1) or not (0).
fn answer(nonces: &[u8], file: u8, length: u64, digest: &[u8], intact: u8) -> Vec<u8> {
    [
        b"file".as_slice(),
        nonces,
        &[file],
        &length.to_le_bytes(),
        digest,
        &[intact],
    ]
    .concat()
}

/// Holds bytes moved to `rate` a second (0: as fast as they go).
struct Pace {
    since: Instant,
    moved: u64,
    rate: u64,
}

impl Pace {
    fn after(&mut self, bytes: usize, rate: u64) {
        if rate != self.rate {
            (self.since, self.moved, self.rate) = (Instant::now(), 0, rate);
        }
        if rate == 0 {
            return;
        }
        self.moved += bytes as u64;
        let due = Duration::from_secs_f64(self.moved as f64 / rate as f64);
        if let Some(wait) = due.checked_sub(self.since.elapsed()) {
            std::thread::sleep(wait);
        }
    }
}

/// One of the places counted in `of`, free again when dropped; none when `most` are taken.
struct Place<'a>(&'a AtomicUsize);

impl<'a> Place<'a> {
    fn take(of: &'a AtomicUsize, most: usize) -> Option<Place<'a>> {
        of.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
            (n < most).then_some(n + 1)
        })
        .ok()
        .map(|_| Place(of))
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A question for a file, its MAGIC read already.
fn give_one(
    mut peer: TcpStream,
    folder: &Path,
    key: &Key,
    seals: &Seals,
    giving: &AtomicUsize,
) -> io::Result<()> {
    let mut theirs = [0; 16];
    peer.read_exact(&mut theirs)?;
    let own: [u8; 16] = random()?;
    peer.write_all(&own)?;
    let nonces = [&theirs[..], &own].concat();
    let mut asked = [0; 33];
    peer.read_exact(&mut asked)?;
    let file = asked[0];
    ring::hmac::verify(key.raw(), &question(&nonces, file), &asked[1..])
        .map_err(|_| fail("asked without the ring's secret"))?;
    // the place after the last file is the signed list of the files
    if usize::from(file) == FILES {
        return give_the_list(peer, folder, key, &nonces);
    }
    let path = folder.join(files::name(usize::from(file) % FILES));
    let sound = |path: &Path| {
        std::fs::metadata(path)
            .is_ok_and(|m| seals.is_sound(usize::from(file), m.len(), seal::modified_ns(&m)))
    };
    if usize::from(file) >= FILES || files::look(&path, usize::from(file)).is_err() || !sound(&path)
    {
        return peer.write_all(&[NOT_HELD, 0, 0, 0, 0, 0, 0, 0, 0]);
    }
    // only a question with the ring's secret takes one of the places
    let Some(_place) = Place::take(giving, GIVING) else {
        return peer.write_all(&[BUSY, 0, 0, 0, 0, 0, 0, 0, 0]);
    };
    let mut input = std::fs::File::open(&path)?;
    let before = input.metadata()?;
    let length = before.len();
    peer.write_all(&[GIVEN])?;
    peer.write_all(&length.to_le_bytes())?;
    let (mut block, mut digest, mut left) = (vec![0; BLOCK], Sha256::new(), length);
    while left > 0 {
        let n = (left.min(BLOCK as u64)) as usize;
        input.read_exact(&mut block[..n])?;
        digest.update(&block[..n]);
        peer.write_all(&block[..n])?;
        left -= n as u64;
    }
    let digest: [u8; 32] = digest.finalize().into();
    // what was read out is what the seal says, and the file is as it was when it was found sound
    let intact = u8::from(
        seals.digest(usize::from(file)) == Some(digest)
            && std::fs::metadata(&path).is_ok_and(|m| {
                m.len() == length && seal::modified_ns(&m) == seal::modified_ns(&before)
            }),
    );
    if intact == 0 {
        // it is read again by the check of the folder, and not given until it is found sound
        seals.forget(usize::from(file));
    }
    peer.write_all(&[intact])?;
    peer.write_all(
        ring::hmac::sign(key.raw(), &answer(&nonces, file, length, &digest, intact)).as_ref(),
    )?;
    peer.flush()
}

/// The signed list of the files, whole, if this PC holds one. Whether it is signed by the ring's builder is not looked at here: whoever takes it checks the signature.
fn give_the_list(mut peer: TcpStream, folder: &Path, key: &Key, nonces: &[u8]) -> io::Result<()> {
    let mut text = Vec::new();
    let read = std::fs::File::open(folder.join(manifest::NAME)).and_then(|file| {
        file.take(manifest::LONGEST as u64 + 1)
            .read_to_end(&mut text)
    });
    if read.is_err() || text.is_empty() || text.len() > manifest::LONGEST {
        return peer.write_all(&[NOT_HELD, 0, 0, 0, 0, 0, 0, 0, 0]);
    }
    peer.write_all(&[GIVEN])?;
    peer.write_all(&(text.len() as u64).to_le_bytes())?;
    peer.write_all(&text)?;
    let digest: [u8; 32] = Sha256::digest(&text).into();
    peer.write_all(&[1])?;
    peer.write_all(
        ring::hmac::sign(
            key.raw(),
            &answer(nonces, FILES as u8, text.len() as u64, &digest, 1),
        )
        .as_ref(),
    )?;
    peer.flush()
}

/// Gives the folder's files to whoever asks with the ring's secret, on a thread of its own for each, `GIVING` at once; and passes the conversations other PCs' doors ask of this PC's node 0 (`talk`), `TALKS` at once
/// (they last as long as a program asks, and are not counted among the questions).
pub fn give(
    listener: TcpListener,
    folder: PathBuf,
    key: Key,
    seals: Arc<Seals>,
    talk: Arc<talk::Giver>,
    say: impl Fn(String) + Send + Sync + 'static,
) {
    let (answering, giving, talks, say) = (
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(say),
    );
    std::thread::spawn(move || {
        for peer in listener.incoming().flatten() {
            if answering.load(Ordering::SeqCst) >= ANSWERING {
                continue;
            }
            answering.fetch_add(1, Ordering::SeqCst);
            let (folder, key, seals, answering, giving, talk, talks, say) = (
                folder.clone(),
                key.clone(),
                seals.clone(),
                answering.clone(),
                giving.clone(),
                talk.clone(),
                talks.clone(),
                say.clone(),
            );
            std::thread::spawn(move || {
                let from = peer.peer_addr().map(|a| a.to_string()).unwrap_or_default();
                let mut magic = [0; 4];
                let asked = peer
                    .set_read_timeout(Some(Duration::from_secs(20)))
                    .and_then(|()| peer.set_write_timeout(Some(SILENCE)))
                    .and_then(|()| (&peer).read_exact(&mut magic));
                match asked {
                    Ok(()) if &magic == MAGIC => {
                        if let Err(e) = give_one(peer, &folder, &key, &seals, &giving) {
                            say(format!("giving a file to {from}: {e}"));
                        }
                        answering.fetch_sub(1, Ordering::SeqCst);
                    }
                    Ok(()) if &magic == talk::MAGIC => {
                        answering.fetch_sub(1, Ordering::SeqCst);
                        let Some(_place) = Place::take(&talks, TALKS) else {
                            return;
                        };
                        if let Err(e) = talk::answer(peer, &talk) {
                            say(format!("a conversation asked from {from}: {e}"));
                        }
                    }
                    Ok(()) => {
                        say(format!(
                            "giving a file to {from}: not a question for a file"
                        ));
                        answering.fetch_sub(1, Ordering::SeqCst);
                    }
                    Err(e) => {
                        say(format!("giving a file to {from}: {e}"));
                        answering.fetch_sub(1, Ordering::SeqCst);
                    }
                }
            });
        }
    });
}

/// What a copy under way tells.
#[derive(Default)]
pub struct Progress {
    pub done: AtomicU64,
    pub of: AtomicU64,
}

/// A file to be had: from whom, into which folder, and the model it has to be of.
pub struct Wanted<'a> {
    pub from: SocketAddr,
    pub folder: &'a Path,
    pub key: &'a Key,
    /// Where a file that arrived is sealed and found sound.
    pub seals: &'a Seals,
    pub file: usize,
    pub model: Option<Model>,
    /// What the builder's signed list says this file is: a file of another length is refused before it is moved, and one of other contents before it takes its name (None: the seals alone).
    pub signed: Option<Entry>,
}

/// How asking for a file ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taken {
    /// It is in the folder, under its name, with its seal: the digest of what arrived.
    Arrived([u8; 32]),
    /// That PC is giving to others now.
    Busy,
    /// It was broken off: it is not wanted any more.
    Left,
}

/// Copies the file from the supervisor that holds it. `rate` is asked as it goes: the bytes a second it may take at most (0: as fast as it goes), or nothing when the file is not wanted any more. `begun` is
/// called when it starts to arrive.
pub fn take(
    wanted: &Wanted<'_>,
    rate: impl Fn() -> Option<u64>,
    progress: &Progress,
    begun: impl FnOnce(),
) -> io::Result<Taken> {
    let part = wanted
        .folder
        .join(format!(".copying-{:02}.part", wanted.file));
    let taken = take_into(&part, wanted, rate, progress, begun).and_then(|taken| {
        let Taken::Arrived(digest) = taken else {
            return Ok(taken);
        };
        let of = files::look(&part, wanted.file).map_err(|e| fail(&e))?;
        if wanted.model.is_some_and(|model| model != of) {
            return Err(fail("the file is of another model"));
        }
        // sealed with what arrived before it takes its name: a file never stands there without its seal
        let length = std::fs::metadata(&part)?.len();
        let (path, seal_file) = (
            wanted.folder.join(files::name(wanted.file)),
            seal::seal_path(wanted.folder, wanted.file),
        );
        seal::write_seal(
            &seal_file,
            &Seal {
                digest,
                size: length,
            },
        )?;
        std::fs::rename(&part, &path)?;
        let meta = std::fs::metadata(&path)?;
        wanted
            .seals
            .record(wanted.file, meta.len(), seal::modified_ns(&meta), digest);
        Ok(Taken::Arrived(digest))
    });
    if !matches!(taken, Ok(Taken::Arrived(_))) {
        let _ = std::fs::remove_file(&part);
    }
    taken
}

/// Asks the supervisor at `from` for place `file` (a node file, or the signed list: `FILES`): the connection and the nonces both ends signed their answer with.
fn ask(from: SocketAddr, key: &Key, file: u8) -> io::Result<(TcpStream, Vec<u8>)> {
    let mut peer = TcpStream::connect_timeout(&from, Duration::from_secs(5))?;
    peer.set_read_timeout(Some(SILENCE))?;
    peer.set_write_timeout(Some(Duration::from_secs(20)))?;
    let own: [u8; 16] = random()?;
    peer.write_all(&[MAGIC.as_slice(), &own].concat())?;
    let mut theirs = [0; 16];
    peer.read_exact(&mut theirs)?;
    let nonces = [own, theirs].concat();
    let tag = ring::hmac::sign(key.raw(), &question(&nonces, file));
    peer.write_all(&[&[file], tag.as_ref()].concat())?;
    Ok((peer, nonces))
}

/// The signed list of the files from the supervisor at `from` (none if it holds none), as that PC sent it: the caller checks it against the builder's key (`manifest::verify`), which is what makes it the builder's and not that PC's.
pub fn take_list(from: SocketAddr, key: &Key) -> io::Result<Option<String>> {
    let (mut peer, nonces) = ask(from, key, FILES as u8)?;
    let mut head = [0; 9];
    peer.read_exact(&mut head)?;
    if head[0] == NOT_HELD {
        return Ok(None);
    }
    let length = u64::from_le_bytes(head[1..].try_into().expect("eight bytes"));
    if head[0] != GIVEN || length == 0 || length > manifest::LONGEST as u64 {
        return Err(fail("the list is not given"));
    }
    let mut text = vec![0; length as usize];
    peer.read_exact(&mut text)?;
    let mut end = [0; 33];
    peer.read_exact(&mut end)?;
    let digest: [u8; 32] = Sha256::digest(&text).into();
    ring::hmac::verify(
        key.raw(),
        &answer(&nonces, FILES as u8, length, &digest, end[0]),
        &end[1..],
    )
    .map_err(|_| fail("what arrived is not what a holder of the ring's secret sent"))?;
    String::from_utf8(text)
        .map(Some)
        .map_err(|_| fail("the list is not text"))
}

fn take_into(
    part: &Path,
    wanted: &Wanted<'_>,
    rate: impl Fn() -> Option<u64>,
    progress: &Progress,
    begun: impl FnOnce(),
) -> io::Result<Taken> {
    let Wanted {
        from,
        key,
        file,
        signed,
        ..
    } = *wanted;
    let file = u8::try_from(file).map_err(|_| fail("no such file"))?;
    let (mut peer, nonces) = ask(from, key, file)?;
    let mut head = [0; 9];
    peer.read_exact(&mut head)?;
    let length = u64::from_le_bytes(head[1..].try_into().expect("eight bytes"));
    if head[0] == BUSY {
        return Ok(Taken::Busy);
    }
    if head[0] != GIVEN || length == 0 || length > LONGEST_FILE {
        return Err(fail("the file is not given"));
    }
    // not the length the builder signed: nothing of it is moved
    if signed.is_some_and(|entry| entry.size != length) {
        return Err(fail(
            "that PC's file is not the length the signed list says",
        ));
    }
    progress.done.store(0, Ordering::Relaxed);
    progress.of.store(length, Ordering::Relaxed);
    begun();
    let mut out = std::fs::File::create(part)?;
    let (mut block, mut digest, mut left) = (vec![0; BLOCK], Sha256::new(), length);
    let mut pace = Pace {
        since: Instant::now(),
        moved: 0,
        rate: 0,
    };
    while left > 0 {
        let n = (left.min(BLOCK as u64)) as usize;
        peer.read_exact(&mut block[..n])?;
        digest.update(&block[..n]);
        out.write_all(&block[..n])?;
        left -= n as u64;
        progress.done.store(length - left, Ordering::Relaxed);
        match rate() {
            Some(rate) => pace.after(n, rate),
            None => return Ok(Taken::Left),
        }
    }
    let mut end = [0; 33];
    peer.read_exact(&mut end)?;
    let digest: [u8; 32] = digest.finalize().into();
    ring::hmac::verify(
        key.raw(),
        &answer(&nonces, file, length, &digest, end[0]),
        &end[1..],
    )
    .map_err(|_| fail("what arrived is not what a holder of the ring's secret sent"))?;
    if end[0] != 1 {
        return Err(fail(
            "that PC's file is not what its seal says: it is damaged there",
        ));
    }
    // a PC with the ring's secret can send any file with a seal of its own: only the builder's list says what the file is
    if signed.is_some_and(|entry| entry.digest != digest) {
        return Err(fail(
            "what arrived is not the file the signed list says: it was sent by a PC that holds the ring's secret, and it is not the builder's",
        ));
    }
    out.sync_all()?;
    Ok(Taken::Arrived(digest))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supervisor::files::{look, name, pretend, test_folder};
    use crate::supervisor::seal::{Manner, Signed, check_files, read_seal, seal_path};

    /// Looks at a folder as the supervisor does at its start: every whole file is sealed and found sound.
    fn found_sound(folder: &Path) -> Arc<Seals> {
        let seals = Arc::new(Seals::new());
        check_files(
            folder,
            &seals,
            &Manner {
                signed: Signed::Off,
                scrub_every: None,
                quiet_from: Duration::ZERO,
                wait: &|| false,
                rate: u64::MAX,
            },
        );
        seals
    }

    fn holder(what: &str, secret: u8, bytes: usize) -> (PathBuf, SocketAddr, Arc<Seals>) {
        let folder = test_folder(what);
        pretend(&folder, 3, "LLLF", bytes);
        let seals = found_sound(&folder);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = listener.local_addr().unwrap();
        give(
            listener,
            folder.clone(),
            Key::new(&[secret; 32], "copies"),
            seals.clone(),
            no_node_here(secret),
            |_| {},
        );
        (folder, at, seals)
    }

    /// A PC whose node is not node 0 of any ring: a conversation asked of it is refused.
    fn no_node_here(secret: u8) -> Arc<talk::Giver> {
        Arc::new(talk::Giver {
            key: Key::new(&[secret; 32], "talk"),
            here: Arc::default(),
            local_key: None,
        })
    }

    #[test]
    fn the_port_of_the_files_passes_conversations_to_node_zero_too() {
        use std::io::{BufRead, BufReader};
        let folder = test_folder("talking");
        pretend(&folder, 3, "LLLF", 1 << 20);
        let seals = found_sound(&folder);
        // a node 0 that says back every line
        let node = TcpListener::bind("127.0.0.1:0").unwrap();
        let node_at = node.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in node.incoming().flatten() {
                let mut out = stream.try_clone().unwrap();
                for line in BufReader::new(stream).lines().map_while(Result::ok) {
                    let _ = writeln!(out, "{line}");
                }
            }
        });
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = listener.local_addr().unwrap();
        let here = Arc::new(std::sync::Mutex::new(talk::Here {
            epoch: 3,
            node: Some(node_at),
        }));
        give(
            listener,
            folder.clone(),
            Key::new(&[5; 32], "copies"),
            seals,
            Arc::new(talk::Giver {
                key: Key::new(&[5; 32], "talk"),
                here,
                local_key: None,
            }),
            |_| {},
        );
        let (mut send, receive, _) = talk::open(at, &Key::new(&[5; 32], "talk"), 3).unwrap();
        writeln!(send, "{{\"append\":[1]}}").unwrap();
        send.flush().unwrap();
        let mut receive = BufReader::new(receive);
        let mut line = String::new();
        receive.read_line(&mut line).unwrap();
        assert_eq!(line, "{\"append\":[1]}\n");
        // a file is given on the same port while the conversation goes on, and the conversation is not one of the questions answered at once
        let to = test_folder("talking-to");
        let (progress, mine) = (Progress::default(), Seals::new());
        let model = look(&folder.join(name(3)), 3).unwrap();
        let wanted = Wanted {
            from: at,
            folder: &to,
            key: &Key::new(&[5; 32], "copies"),
            seals: &mine,
            file: 3,
            model: Some(model),
            signed: None,
        };
        assert!(matches!(
            take(&wanted, || Some(0), &progress, || {}),
            Ok(Taken::Arrived(_))
        ));
        writeln!(send, "{{\"append\":[2]}}").unwrap();
        send.flush().unwrap();
        line.clear();
        receive.read_line(&mut line).unwrap();
        assert_eq!(line, "{\"append\":[2]}\n");
        // a question that is neither is closed unanswered
        let mut stranger = TcpStream::connect(at).unwrap();
        stranger.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
        stranger
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        assert!(matches!(stranger.read(&mut [0; 1]), Ok(0) | Err(_)));
        std::fs::remove_dir_all(folder).unwrap();
        std::fs::remove_dir_all(to).unwrap();
    }

    #[test]
    fn a_file_arrives_whole_and_takes_its_name_only_then() {
        let (from, at, _) = holder("giving", 5, 3 << 20);
        let to = test_folder("taking");
        let (key, progress, mine) = (
            Key::new(&[5; 32], "copies"),
            Progress::default(),
            Seals::new(),
        );
        let model = look(&from.join(name(3)), 3).unwrap();
        let get = |key: &Key, file, model| {
            take(
                &Wanted {
                    from: at,
                    folder: &to,
                    key,
                    seals: &mine,
                    file,
                    model,
                    signed: None,
                },
                || Some(0),
                &progress,
                || {},
            )
        };
        let Taken::Arrived(digest) = get(&key, 3, Some(model)).expect("the file") else {
            panic!("it arrived")
        };
        assert_eq!(
            std::fs::read(to.join(name(3))).unwrap(),
            std::fs::read(from.join(name(3))).unwrap()
        );
        assert_eq!(
            progress.done.load(Ordering::Relaxed),
            progress.of.load(Ordering::Relaxed)
        );
        // it arrives sealed, with the seal the giver has, and found sound here at once
        let seal = read_seal(&seal_path(&to, 3)).expect("a seal");
        assert_eq!(
            (seal.digest, Some(seal.digest), seal.size),
            (
                digest,
                mine.digest(3),
                std::fs::metadata(to.join(name(3))).unwrap().len()
            )
        );
        assert_eq!(read_seal(&seal_path(&from, 3)), Some(seal));
        assert_eq!(mine.sound_mask(&to), 0b1000);
        // a file the other PC does not hold, a model that is not the ring's, a ring with another secret: nothing is left
        std::fs::remove_file(to.join(name(3))).unwrap();
        std::fs::remove_file(seal_path(&to, 3)).unwrap();
        assert!(get(&key, 4, None).is_err());
        assert!(get(&key, 3, Some(model ^ 1)).is_err());
        assert!(get(&Key::new(&[6; 32], "copies"), 3, None).is_err());
        assert_eq!(std::fs::read_dir(&to).unwrap().count(), 0);
        std::fs::remove_dir_all(from).unwrap();
        std::fs::remove_dir_all(to).unwrap();
    }

    #[test]
    fn a_file_that_is_not_what_its_seal_says_is_not_given_and_one_that_went_bad_unseen_says_so() {
        let (from, at, seals) = holder("damaged-giving", 5, 3 << 20);
        let (to, key, mine) = (
            test_folder("damaged-taking"),
            Key::new(&[5; 32], "copies"),
            Seals::new(),
        );
        let wanted = Wanted {
            from: at,
            folder: &to,
            key: &key,
            seals: &mine,
            file: 3,
            model: None,
            signed: None,
        };
        // a flipped byte that left the time as it was: the giver still takes the file for sound, reads it out, finds it is not what its seal says, says so, and gives it no more
        let path = from.join(name(3));
        let before = std::fs::metadata(&path).unwrap().modified().unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[2 << 20] ^= 0x55;
        std::fs::write(&path, bytes).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(before)
            .unwrap();
        let why = take(&wanted, || Some(0), &Progress::default(), || {})
            .expect_err("a damaged file")
            .to_string();
        assert!(why.contains("not what its seal says"), "{why}");
        assert_eq!(
            std::fs::read_dir(&to).unwrap().count(),
            0,
            "nothing of it is left"
        );
        assert_eq!(
            seals.mask(),
            0,
            "the giver does not count it sound any more"
        );
        // and it is not given again: it is not held until it is found sound again
        let why = take(&wanted, || Some(0), &Progress::default(), || {})
            .expect_err("not given")
            .to_string();
        assert!(why.contains("not given"), "{why}");
        // a file not yet read through (no seal known) is not given either
        std::fs::remove_file(seal_path(&from, 3)).unwrap();
        pretend(&from, 3, "LLLF", 1 << 20);
        assert!(take(&wanted, || Some(0), &Progress::default(), || {}).is_err());
        assert_eq!(std::fs::read_dir(&to).unwrap().count(), 0);
        std::fs::remove_dir_all(from).unwrap();
        std::fs::remove_dir_all(to).unwrap();
    }

    #[test]
    fn a_copy_keeps_to_the_rate_it_is_given() {
        let (from, at, _) = holder("slow-giving", 5, 3 << 20);
        let to = test_folder("slow-taking");
        let (began, key, mine) = (Instant::now(), Key::new(&[5; 32], "copies"), Seals::new());
        let wanted = Wanted {
            from: at,
            folder: &to,
            key: &key,
            seals: &mine,
            file: 3,
            model: None,
            signed: None,
        };
        assert!(matches!(
            take(&wanted, || Some(8 << 20), &Progress::default(), || {}).expect("the file"),
            Taken::Arrived(_)
        ));
        assert!(
            began.elapsed() >= Duration::from_millis(300),
            "3 MB at 8 MB a second"
        );
        // one not wanted any more is broken off and leaves nothing (no seal either)
        std::fs::remove_file(to.join(name(3))).unwrap();
        std::fs::remove_file(seal_path(&to, 3)).unwrap();
        let progress = Progress::default();
        assert_eq!(
            take(
                &wanted,
                || (progress.done.load(Ordering::Relaxed) < 2 << 20).then_some(0),
                &progress,
                || {}
            )
            .expect("broken off"),
            Taken::Left
        );
        assert_eq!(std::fs::read_dir(&to).unwrap().count(), 0);
        std::fs::remove_dir_all(from).unwrap();
        std::fs::remove_dir_all(to).unwrap();
    }

    #[test]
    fn a_file_is_taken_only_if_it_is_what_the_signed_list_says() {
        let (from, at, _) = holder("signed-giving", 5, 3 << 20);
        let (digest, size) = seal::hash_file(&from.join(name(3)), |_| {}).unwrap();
        let (to, key, mine) = (
            test_folder("signed-taking"),
            Key::new(&[5; 32], "copies"),
            Seals::new(),
        );
        let get = |entry: Entry, progress: &Progress| {
            take(
                &Wanted {
                    from: at,
                    folder: &to,
                    key: &key,
                    seals: &mine,
                    file: 3,
                    model: None,
                    signed: Some(entry),
                },
                || Some(0),
                progress,
                || {},
            )
        };
        // a PC with the ring's secret sends a file whose seal is its own: it is moved, found not to be the one the builder signed, and nothing of it is left
        let why = get(
            Entry {
                digest: [9; 32],
                size,
            },
            &Progress::default(),
        )
        .expect_err("not the signed file")
        .to_string();
        assert!(why.contains("not the file the signed list says"), "{why}");
        assert_eq!(std::fs::read_dir(&to).unwrap().count(), 0);
        assert_eq!(mine.mask(), 0);
        // another length: refused before a byte of it is moved
        let progress = Progress::default();
        let why = get(
            Entry {
                digest,
                size: size + 1,
            },
            &progress,
        )
        .expect_err("not the signed length")
        .to_string();
        assert!(why.contains("length"), "{why}");
        assert_eq!(progress.done.load(Ordering::Relaxed), 0);
        assert_eq!(std::fs::read_dir(&to).unwrap().count(), 0);
        // what the list says arrives, sealed, and is found sound
        assert_eq!(
            get(Entry { digest, size }, &Progress::default()).expect("the file"),
            Taken::Arrived(digest)
        );
        assert_eq!(mine.sound_mask(&to), 0b1000);
        std::fs::remove_dir_all(from).unwrap();
        std::fs::remove_dir_all(to).unwrap();
    }

    #[test]
    fn the_signed_list_is_given_whole_and_a_pc_with_none_says_so() {
        let folder = test_folder("list-giving");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = listener.local_addr().unwrap();
        give(
            listener,
            folder.clone(),
            Key::new(&[5; 32], "copies"),
            Arc::new(Seals::new()),
            no_node_here(5),
            |_| {},
        );
        let key = Key::new(&[5; 32], "copies");
        assert_eq!(take_list(at, &key).unwrap(), None, "none is held");
        let (secret, public) = manifest::new_key().unwrap();
        let text = manifest::sign(
            &secret,
            7,
            &std::array::from_fn(|i| Entry {
                digest: [i as u8; 32],
                size: 10 + i as u64,
            }),
        )
        .unwrap();
        manifest::keep(&folder, &text).unwrap();
        let taken = take_list(at, &key).unwrap().expect("the list");
        assert_eq!(taken, text);
        assert_eq!(manifest::verify(&taken, &public).unwrap().made, 7);
        // a ring with another secret is not answered, and a file too long to be a list is not given as one
        assert!(take_list(at, &Key::new(&[6; 32], "copies")).is_err());
        std::fs::write(
            folder.join(manifest::NAME),
            "x".repeat(manifest::LONGEST + 1),
        )
        .unwrap();
        assert_eq!(take_list(at, &key).unwrap(), None);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_third_pc_is_told_the_giver_is_busy() {
        let (from, at, _) = holder("busy-giving", 5, 48 << 20);
        let key = Key::new(&[5; 32], "copies");
        let (started, both) = std::sync::mpsc::channel();
        let slow: Vec<_> = (0..2)
            .map(|k| {
                let (key, started, to) = (
                    key.clone(),
                    started.clone(),
                    test_folder(&format!("busy-slow-{k}")),
                );
                std::thread::spawn(move || {
                    let mine = Seals::new();
                    let got = take(
                        &Wanted {
                            from: at,
                            folder: &to,
                            key: &key,
                            seals: &mine,
                            file: 3,
                            model: None,
                            signed: None,
                        },
                        || Some(16 << 20),
                        &Progress::default(),
                        || started.send(()).unwrap(),
                    );
                    std::fs::remove_dir_all(to).unwrap();
                    got
                })
            })
            .collect();
        both.recv().unwrap();
        both.recv().unwrap();
        let (to, mine) = (test_folder("busy-third"), Seals::new());
        assert_eq!(
            take(
                &Wanted {
                    from: at,
                    folder: &to,
                    key: &key,
                    seals: &mine,
                    file: 3,
                    model: None,
                    signed: None
                },
                || Some(0),
                &Progress::default(),
                || {}
            )
            .expect("an answer"),
            Taken::Busy
        );
        assert_eq!(std::fs::read_dir(&to).unwrap().count(), 0);
        for thread in slow {
            assert!(matches!(
                thread.join().unwrap().expect("the file"),
                Taken::Arrived(_)
            ));
        }
        std::fs::remove_dir_all(from).unwrap();
        std::fs::remove_dir_all(to).unwrap();
    }
}
