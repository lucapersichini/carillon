//! THE SEALS OF THE NODE FILES (roadmap R1, "node files have no checksum"). Next to every node file the supervisor keeps a seal, `node-NN-of-16.bundle.sha256`: the SHA-256 of the file and its length. A file counts as held,
//! is given to other PCs and is read by the node only once it is sound: its contents hashed and found to be what its seal says. What this keeps out: a file cut short or changed by a failing disk, by a copy that went wrong
//! or by a program that wrote into it, on this PC or on the PC a copy came from. What it does not: a PC that holds the ring's secret and changes both a file and its seal; and a file damaged before its first sight by the
//! supervisor, which is sealed as it is (trust on first use: a file made by `qwen36-ring-bundle` is sealed the first time it is seen, one that arrives by copy is sealed with the digest the giver vouched for).
//!
//! The first check of a file reads it all (about a second a GB on one laptop with the files in the system's cache: PERF-355); the result is remembered by its length and time of change in `verified.json` of the supervisor's
//! own folder, so that a start of the supervisor does not read the files again. A file read through more than `SCRUB_QUIET_FROM` (20 hours) ago is read again, slowly, at the first moment the ring is not at work for a request
//! (`node_status::Activity`), to find damage that changed no time; one read through more than `SCRUB_EVERY` (a day) ago is read again at once, request or none. The time of each reading is kept in `verified.json`, so
//! that a PC that is switched off at night still reads its files again. A file written again more than a moment after its seal was made was replaced on purpose (a new bundle over an old one) and is sealed again;
//! damage that a disk does changes no time, so it is not mistaken for that.
use super::files::{self, name};
use super::manifest::Manifest;
use super::plan::FILES;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// A file read through longer ago than this is read again whatever the node is doing: the longest a file goes without being read to find damage that left its length and time as they were.
pub const SCRUB_EVERY: Duration = Duration::from_secs(24 * 3600);
/// From this long after its last reading a file is read again at the first quiet moment (no request asked of the ring: `node_status::Activity`); the last hours before `SCRUB_EVERY` are for finding one.
pub const SCRUB_QUIET_FROM: Duration = Duration::from_secs(20 * 3600);
/// How fast that reading goes, bytes a second.
pub const SCRUB_RATE: u64 = 150_000_000;
/// A file whose time of change is later than its seal's by more than this was written again after its seal (a new bundle over an old one): damage a disk does changes no time, so it is sealed again, not set aside.
const REWRITTEN_AFTER_NS: u64 = 2_000_000_000;
/// A file that could not be read or sealed (a full or read-only folder, a failing disk) is not tried again for this long unless it changes: reading all of it again every look would be worse than the trouble.
const TRY_AGAIN_AFTER: Duration = Duration::from_secs(600);
const BLOCK: usize = 1 << 20;

/// Where the seal of file `file` is kept.
pub fn seal_path(folder: &Path, file: usize) -> PathBuf {
    folder.join(format!("{}.sha256", name(file)))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(text: &str) -> Option<[u8; 32]> {
    let text = text.as_bytes();
    if text.len() != 64 {
        return None;
    }
    let digit = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    let mut out = [0_u8; 32];
    for (i, pair) in text.chunks(2).enumerate() {
        out[i] = digit(pair[0])? << 4 | digit(pair[1])?;
    }
    Some(out)
}

/// What a seal says of a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seal {
    pub digest: [u8; 32],
    pub size: u64,
}

impl Seal {
    /// `sha256 <64 hexadecimal digits> <length>`, one line.
    pub fn text(&self) -> String {
        format!("sha256 {} {}\n", hex(&self.digest), self.size)
    }

    pub fn parse(text: &str) -> Option<Seal> {
        let mut words = text.split_whitespace();
        (words.next()? == "sha256").then_some(())?;
        let (digest, size) = (unhex(words.next()?)?, words.next()?.parse().ok()?);
        words.next().is_none().then_some(Seal { digest, size })
    }
}

pub fn read_seal(path: &Path) -> Option<Seal> {
    // a seal is one short line: a file that is not one is not read whole
    let mut text = String::new();
    std::fs::File::open(path)
        .ok()?
        .take(512)
        .read_to_string(&mut text)
        .ok()?;
    Seal::parse(&text)
}

/// The seal written whole or not at all.
pub fn write_seal(path: &Path, seal: &Seal) -> io::Result<()> {
    let part = path.with_extension("sha256.part");
    std::fs::write(&part, seal.text())?;
    std::fs::rename(part, path)
}

/// The SHA-256 of a file and its length, read in blocks; `after` is told how many bytes each block was (to hold the reading to a rate).
pub fn hash_file(path: &Path, mut after: impl FnMut(usize)) -> io::Result<([u8; 32], u64)> {
    let mut input = std::fs::File::open(path)?;
    let (mut block, mut digest, mut total) = (vec![0_u8; BLOCK], Sha256::new(), 0_u64);
    loop {
        let n = input.read(&mut block)?;
        if n == 0 {
            return Ok((digest.finalize().into(), total));
        }
        digest.update(&block[..n]);
        total += n as u64;
        after(n);
    }
}

/// The time a file was changed, in nanoseconds since 1970 (0 where the system does not say).
pub fn modified_ns(meta: &std::fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as u64)
}

#[derive(Clone, Copy, Debug)]
struct Sound {
    size: u64,
    modified: u64,
    digest: [u8; 32],
    /// When it was last read through (kept in `verified.json`, so that a PC that is switched off at night still reads its files again: the time of the PC, not of the program).
    checked: SystemTime,
}

/// The files found sound, by place: what the file was when it was read (length, time of change) and its digest.
#[derive(Default)]
pub struct Seals {
    sound: Mutex<[Option<Sound>; FILES]>,
    /// The files that could not be read or sealed, as they were (length, time of change) and when.
    trouble: Mutex<[Option<(u64, u64, Instant)>; FILES]>,
    /// Where the files found sound are remembered between starts.
    kept: Option<PathBuf>,
}

impl Seals {
    /// No file sound yet, nothing remembered.
    pub fn new() -> Self {
        Seals::default()
    }

    /// The files remembered in `own/verified.json`, each taken as sound only while its length and time of change are as they were.
    pub fn open(own: &Path) -> Self {
        let kept = own.join("verified.json");
        let seals = Seals {
            kept: Some(kept.clone()),
            ..Seals::default()
        };
        if let Some(Value::Object(entries)) = std::fs::read_to_string(&kept)
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
        {
            let mut sound = seals.sound.lock().expect("seals");
            for file in 0..FILES {
                let Some(e) = entries.get(&name(file)) else {
                    continue;
                };
                if let (Some(size), Some(modified), Some(digest)) = (
                    e["size"].as_u64(),
                    e["modified_ns"].as_u64(),
                    e["sha256"].as_str().and_then(unhex),
                ) {
                    // a time of reading that is not there (a file of an earlier version) or is in the future is taken as now
                    let checked = e["checked_unix"]
                        .as_u64()
                        .map(|s| UNIX_EPOCH + Duration::from_secs(s))
                        .filter(|at| *at <= SystemTime::now())
                        .unwrap_or_else(SystemTime::now);
                    sound[file] = Some(Sound {
                        size,
                        modified,
                        digest,
                        checked,
                    });
                }
            }
        }
        seals
    }

    fn keep(&self, sound: &[Option<Sound>; FILES]) {
        let Some(path) = &self.kept else { return };
        let entries: serde_json::Map<String, Value> = (0..FILES)
            .filter_map(|f| sound[f].map(|s| (name(f), json!({"size": s.size, "modified_ns": s.modified, "sha256": hex(&s.digest), "checked_unix": s.checked.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())}))))
            .collect();
        let part = path.with_extension("json.part");
        if std::fs::write(&part, Value::Object(entries).to_string()).is_ok() {
            let _ = std::fs::rename(part, path);
        }
    }

    /// Whether `file` was found sound when it had this length and time of change.
    pub fn is_sound(&self, file: usize, size: u64, modified: u64) -> bool {
        self.sound.lock().expect("seals")[file]
            .is_some_and(|s| s.size == size && s.modified == modified)
    }

    /// The digest of a file found sound.
    pub fn digest(&self, file: usize) -> Option<[u8; 32]> {
        self.sound.lock().expect("seals")[file].map(|s| s.digest)
    }

    /// The length and time of change of `file` when it was found sound.
    pub fn state(&self, file: usize) -> Option<(u64, u64)> {
        self.sound.lock().expect("seals")[file].map(|s| (s.size, s.modified))
    }

    /// The files found sound.
    pub fn mask(&self) -> u16 {
        let sound = self.sound.lock().expect("seals");
        (0..FILES)
            .filter(|&f| sound[f].is_some())
            .fold(0, |mask, f| mask | 1 << f)
    }

    /// The files of `folder` that are there as they were when found sound (a file written again since is not).
    pub fn sound_mask(&self, folder: &Path) -> u16 {
        (0..FILES)
            .filter(|&f| {
                std::fs::metadata(folder.join(name(f)))
                    .is_ok_and(|m| self.is_sound(f, m.len(), modified_ns(&m)))
            })
            .fold(0, |mask, f| mask | 1 << f)
    }

    /// `file` was read and is what its seal says (or was sealed now), or arrived with the digest its giver vouched for.
    pub fn record(&self, file: usize, size: u64, modified: u64, digest: [u8; 32]) {
        let mut sound = self.sound.lock().expect("seals");
        sound[file] = Some(Sound {
            size,
            modified,
            digest,
            checked: SystemTime::now(),
        });
        self.keep(&sound);
    }

    /// `file` is not known to be sound: it is read again.
    pub fn forget(&self, file: usize) {
        let mut sound = self.sound.lock().expect("seals");
        if sound[file].take().is_some() {
            self.keep(&sound);
        }
    }

    /// `file`, as it is, could not be read or sealed.
    fn troubled(&self, file: usize, size: u64, modified: u64) {
        self.trouble.lock().expect("seals")[file] = Some((size, modified, Instant::now()));
    }

    /// Whether `file`, as it is, failed lately: it is left alone until it changes or the time is up.
    fn lately_troubled(&self, file: usize, size: u64, modified: u64) -> bool {
        self.trouble.lock().expect("seals")[file]
            .is_some_and(|(s, m, at)| s == size && m == modified && at.elapsed() < TRY_AGAIN_AFTER)
    }

    /// Whether `file` was last read through longer ago than `every`.
    fn due(&self, file: usize, every: Duration) -> bool {
        self.sound.lock().expect("seals")[file]
            .is_some_and(|s| s.checked.elapsed().unwrap_or(Duration::ZERO) >= every)
    }
}

/// What a look at the folder did, for the supervisor's words.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Done {
    pub said: Vec<String>,
    /// Whether a file was read through.
    pub read: bool,
}

/// What the files are held to besides their seals.
#[derive(Clone, Copy)]
pub enum Signed<'a> {
    /// No builder's key is given: a file is believed as it is first seen (trust on first use) and by its seal after that.
    Off,
    /// A builder's key is given and no list signed by it is here (yet): no file is believed, whatever its seal says.
    Missing,
    /// A list signed by the builder: a file is believed only if it is what the list says (its seal is then only a note of it).
    List(&'a Manifest),
}

/// What `check_files` is told of how it may go.
pub struct Manner<'a> {
    pub signed: Signed<'a>,
    /// Every file read through longer ago than this is read again whatever `wait` says (None: files are never read again).
    pub scrub_every: Option<Duration>,
    /// A file read through longer ago than this (and not yet `scrub_every`) is read again at a moment when `wait` says no.
    pub quiet_from: Duration,
    /// Whether a reading that is not the first of a file must wait now (the ring is at work for a request), and the bytes a second it may go at.
    pub wait: &'a dyn Fn() -> bool,
    pub rate: u64,
}

/// A file that is not what it should be is renamed `NAME.damaged` (an earlier one of that name is replaced), its seal removed and it forgotten, so that it is copied again from a PC that holds it; whether it could be renamed.
fn set_aside(folder: &Path, file: usize, seals: &Seals) -> bool {
    let aside = folder.join(format!("{}.damaged", name(file)));
    let _ = std::fs::remove_file(&aside);
    let moved = std::fs::rename(folder.join(name(file)), &aside).is_ok();
    let _ = std::fs::remove_file(seal_path(folder, file));
    seals.forget(file);
    moved
}

fn aside_said(moved: bool) -> &'static str {
    if moved {
        "set aside as .damaged, to be copied again"
    } else {
        "it could not be set aside"
    }
}

/// One look at the folder: every whole node file that is not known to be sound (or is due to be read again) is read through, compared with its seal and found sound, sealed if it has none, or set aside as damaged
/// (renamed `NAME.damaged`, its seal removed, so that it is copied again from a PC that holds it).
pub fn check_files(folder: &Path, seals: &Seals, manner: &Manner<'_>) -> Done {
    let mut done = Done::default();
    for file in 0..FILES {
        let path = folder.join(name(file));
        let Ok(meta) = std::fs::metadata(&path) else {
            seals.forget(file);
            continue;
        };
        let (size, modified) = (meta.len(), modified_ns(&meta));
        let listed = match manner.signed {
            Signed::Off => None,
            // nothing says which file is the builder's: none is believed, and each is read again when a list comes
            Signed::Missing => {
                seals.forget(file);
                continue;
            }
            Signed::List(list) => Some(list.entry(file)),
        };
        let sound = seals.is_sound(file, size, modified);
        // found sound while another list (or none) was in force, and not what this one says: what was read of it then is what it is, so it is not read again
        if sound
            && let Some(entry) = listed
            && (seals.digest(file) != Some(entry.digest) || size != entry.size)
        {
            let moved = set_aside(folder, file, seals);
            done.said.push(format!(
                "{} is not the file the signed list says; {}",
                name(file),
                aside_said(moved)
            ));
            continue;
        }
        let scrubbing = sound
            && manner
                .scrub_every
                .is_some_and(|every| seals.due(file, manner.quiet_from.min(every)));
        if sound && !scrubbing {
            continue;
        }
        // it is not yet its last day and the ring is at work: not now, at the next look
        let forced = |seals: &Seals| {
            manner
                .scrub_every
                .is_some_and(|every| seals.due(file, every))
        };
        if scrubbing && (manner.wait)() && !forced(seals) {
            continue;
        }
        if files::look(&path, file).is_err() {
            seals.forget(file);
            continue;
        }
        if seals.lately_troubled(file, size, modified) {
            continue;
        }
        let hashed = hash_file(&path, |n| {
            if scrubbing {
                // a request begins in the middle of a reading: it waits for a quiet moment, unless it is the file's last day
                while (manner.wait)() && !forced(seals) {
                    std::thread::sleep(Duration::from_secs(1));
                }
                std::thread::sleep(Duration::from_secs_f64(
                    n as f64 / manner.rate.max(1) as f64,
                ));
            }
        });
        let (digest, bytes) = match hashed {
            Ok(read) => read,
            Err(e) => {
                seals.troubled(file, size, modified);
                done.said.push(format!(
                    "{} could not be read to be checked: {e}",
                    name(file)
                ));
                continue;
            }
        };
        done.read = true;
        // changed while it was read: looked at again
        if std::fs::metadata(&path)
            .is_ok_and(|after| after.len() != size || modified_ns(&after) != modified)
        {
            continue;
        }
        let seal_file = seal_path(folder, file);
        let seal_made = std::fs::metadata(&seal_file).map_or(0, |m| modified_ns(&m));
        let seal = |digest: [u8; 32]| Seal {
            digest,
            size: bytes,
        };
        // with a signed list the list is what counts and the seal only notes it: the file is what the builder signed, or it is not believed (this PC may hold the ring's secret and not be the builder's friend)
        if let Some(entry) = listed {
            if digest != entry.digest || bytes != entry.size {
                let wrong = if bytes != entry.size {
                    format!("{bytes} bytes where it says {}", entry.size)
                } else {
                    "its contents are not what it says".to_string()
                };
                let moved = set_aside(folder, file, seals);
                done.said.push(format!(
                    "{} is not the file the signed list says ({wrong}); {}",
                    name(file),
                    aside_said(moved)
                ));
                continue;
            }
            if read_seal(&seal_file) != Some(seal(digest)) {
                match write_seal(&seal_file, &seal(digest)) {
                    Ok(()) => done.said.push(format!(
                        "{} is what the signed list says (sha256 {}...): sealed",
                        name(file),
                        &hex(&digest)[..16]
                    )),
                    Err(e) => {
                        seals.troubled(file, size, modified);
                        done.said
                            .push(format!("{} could not be sealed: {e}", name(file)));
                        continue;
                    }
                }
            }
            seals.record(file, size, modified, digest);
            continue;
        }
        match read_seal(&seal_file) {
            Some(kept) if kept.digest == digest && kept.size == bytes => {
                seals.record(file, size, modified, digest)
            }
            // written again after its seal was made: replaced on purpose, sealed again
            Some(_) if modified > seal_made.saturating_add(REWRITTEN_AFTER_NS) => {
                match write_seal(&seal_file, &seal(digest)) {
                    Ok(()) => {
                        seals.record(file, size, modified, digest);
                        done.said.push(format!("{} was written again after its seal: sealed again (sha256 {}...), nothing between was checked", name(file), &hex(&digest)[..16]));
                    }
                    Err(e) => {
                        seals.troubled(file, size, modified);
                        done.said
                            .push(format!("{} could not be sealed again: {e}", name(file)));
                    }
                }
            }
            Some(kept) => {
                let wrong = if kept.size != bytes {
                    format!("{bytes} bytes where its seal says {}", kept.size)
                } else {
                    "its contents are not what its seal says".to_string()
                };
                let moved = set_aside(folder, file, seals);
                done.said.push(format!(
                    "{} is damaged ({wrong}); {}",
                    name(file),
                    aside_said(moved)
                ));
            }
            None => match write_seal(&seal_file, &seal(digest)) {
                Ok(()) => {
                    seals.record(file, size, modified, digest);
                    done.said.push(format!("{} sealed (sha256 {}...): it is what it was when first seen, nothing before that was checked", name(file), &hex(&digest)[..16]));
                }
                Err(e) => {
                    seals.troubled(file, size, modified);
                    done.said
                        .push(format!("{} could not be sealed: {e}", name(file)));
                }
            },
        }
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supervisor::files::{pretend, test_folder};
    use crate::supervisor::manifest::Entry;

    fn eager<'a>() -> Manner<'a> {
        Manner {
            signed: Signed::Off,
            scrub_every: None,
            quiet_from: Duration::ZERO,
            wait: &|| false,
            rate: u64::MAX,
        }
    }

    fn flip(path: &Path, at: usize) {
        let mut bytes = std::fs::read(path).unwrap();
        bytes[at] ^= 0x55;
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn a_seal_reads_back_and_a_line_that_is_not_one_reads_as_none() {
        let seal = Seal {
            digest: Sha256::digest(b"x").into(),
            size: 12_345_678_901,
        };
        assert_eq!(Seal::parse(&seal.text()), Some(seal));
        assert_eq!(
            Seal::parse(&format!("  sha256 {} 12345678901 \n", hex(&seal.digest))),
            Some(Seal {
                size: 12_345_678_901,
                ..seal
            })
        );
        for text in [
            "",
            "sha256",
            "md5 00 1",
            "sha256 abc 1",
            &format!("sha256 {} x", hex(&seal.digest)),
            &format!("sha256 {} 1 more", hex(&seal.digest)),
            &format!("sha256 {}g 1", &hex(&seal.digest)[..63]),
        ] {
            assert_eq!(Seal::parse(text), None, "{text}");
        }
        let folder = test_folder("seal-file");
        let path = folder.join("a.sha256");
        write_seal(&path, &seal).unwrap();
        assert_eq!(read_seal(&path), Some(seal));
        assert_eq!(read_seal(&folder.join("none.sha256")), None);
        std::fs::write(&path, vec![b'a'; 100_000]).unwrap();
        assert_eq!(read_seal(&path), None, "a long file is no seal");
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_file_with_no_seal_is_sealed_where_it_is_first_seen_and_a_file_that_matches_its_seal_is_sound()
     {
        let folder = test_folder("seal-first");
        pretend(&folder, 2, "LLLF", 300_000);
        pretend(&folder, 5, "LLLF", 300_000);
        let seals = Seals::new();
        let done = check_files(&folder, &seals, &eager());
        assert_eq!(
            (seals.mask(), done.read, done.said.len()),
            (0b10_0100, true, 2),
            "{:?}",
            done.said
        );
        let kept = read_seal(&seal_path(&folder, 2)).expect("a seal");
        assert_eq!(
            kept.size,
            std::fs::metadata(folder.join(name(2))).unwrap().len()
        );
        assert_eq!(Some(kept.digest), seals.digest(2));
        // nothing more is read while nothing changes
        assert_eq!(check_files(&folder, &seals, &eager()), Done::default());
        // another supervisor (a start again, with nothing kept) reads them again and finds them as their seals say, saying nothing
        let again = Seals::new();
        let done = check_files(&folder, &again, &eager());
        assert_eq!(
            (again.mask(), done.read, done.said.len()),
            (0b10_0100, true, 0),
            "found sound by their seals: {:?}",
            done.said
        );
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_file_changed_after_its_seal_is_set_aside_and_a_file_cut_short_is_not_looked_at() {
        let folder = test_folder("seal-damage");
        for file in [1, 4] {
            pretend(&folder, file, "LLLF", 200_000);
        }
        let seals = Seals::new();
        check_files(&folder, &seals, &eager());
        assert_eq!(seals.mask(), 0b1_0010);
        let sealed = read_seal(&seal_path(&folder, 1)).unwrap();
        // a byte of the body changed (its time changes with it)
        std::thread::sleep(Duration::from_millis(20));
        flip(&folder.join(name(1)), 100_000);
        let done = check_files(&folder, &seals, &eager());
        assert_eq!(seals.mask(), 0b1_0000, "{:?}", done.said);
        assert!(
            done.said[0].contains("damaged") && done.said[0].contains("not what its seal says"),
            "{:?}",
            done.said
        );
        assert!(
            !folder.join(name(1)).exists()
                && folder.join(format!("{}.damaged", name(1))).exists()
                && !seal_path(&folder, 1).exists()
        );
        // the same file put back is sealed again, with the digest it had
        pretend(&folder, 1, "LLLF", 200_000);
        check_files(&folder, &seals, &eager());
        assert_eq!(read_seal(&seal_path(&folder, 1)), Some(sealed));
        // a file cut short is no node file: neither sound nor set aside
        let whole = std::fs::read(folder.join(name(4))).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(folder.join(name(4)), &whole[..whole.len() - 5]).unwrap();
        let done = check_files(&folder, &seals, &eager());
        assert_eq!(
            (seals.mask(), done.said.len()),
            (0b10, 0),
            "{:?}",
            done.said
        );
        assert!(folder.join(name(4)).exists());
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_file_that_cannot_be_sealed_is_not_read_again_at_every_look() {
        let folder = test_folder("seal-trouble");
        pretend(&folder, 2, "LLLF", 100_000);
        // a directory where the seal should be: it cannot be written
        std::fs::create_dir(seal_path(&folder, 2)).unwrap();
        let seals = Seals::new();
        let done = check_files(&folder, &seals, &eager());
        assert!(
            done.read && done.said.len() == 1 && done.said[0].contains("could not be"),
            "{:?}",
            done.said
        );
        assert_eq!(seals.mask(), 0);
        // the next look leaves it alone (nothing read, nothing said) while it is as it was
        assert_eq!(check_files(&folder, &seals, &eager()), Done::default());
        // once it changes, it is tried again
        std::thread::sleep(Duration::from_millis(20));
        pretend(&folder, 2, "LLLF", 100_001);
        assert!(check_files(&folder, &seals, &eager()).read);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_file_written_again_well_after_its_seal_is_sealed_again_and_not_set_aside() {
        let folder = test_folder("seal-rewritten");
        pretend(&folder, 6, "LLLF", 100_000);
        let seals = Seals::new();
        check_files(&folder, &seals, &eager());
        let first = read_seal(&seal_path(&folder, 6)).unwrap();
        // a new bundle over the old one, an hour on
        pretend(&folder, 6, "ANOTHER", 150_000);
        let path = folder.join(name(6));
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(
                std::fs::metadata(seal_path(&folder, 6))
                    .unwrap()
                    .modified()
                    .unwrap()
                    + Duration::from_secs(3600),
            )
            .unwrap();
        let done = check_files(&folder, &seals, &eager());
        assert_eq!(
            (seals.mask(), done.said.len()),
            (0b100_0000, 1),
            "{:?}",
            done.said
        );
        assert!(
            done.said[0].contains("written again after its seal"),
            "{:?}",
            done.said
        );
        let second = read_seal(&seal_path(&folder, 6)).unwrap();
        assert!(second != first && second.size == std::fs::metadata(&path).unwrap().len());
        assert_eq!(seals.sound_mask(&folder), 0b100_0000);
        // written once more, but within moments of the seal: that is damage, not a new bundle
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(
                std::fs::metadata(seal_path(&folder, 6))
                    .unwrap()
                    .modified()
                    .unwrap(),
            )
            .unwrap();
        flip(&path, 90_000);
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(
                std::fs::metadata(seal_path(&folder, 6))
                    .unwrap()
                    .modified()
                    .unwrap()
                    + Duration::from_millis(30),
            )
            .unwrap();
        let done = check_files(&folder, &seals, &eager());
        assert!(done.said[0].contains("damaged"), "{:?}", done.said);
        assert_eq!(seals.sound_mask(&folder), 0);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn damage_that_left_the_time_as_it_was_is_found_by_reading_again_and_a_wrong_length_is_damage()
    {
        let folder = test_folder("seal-scrub");
        pretend(&folder, 3, "LLLF", 200_000);
        let seals = Seals::new();
        check_files(&folder, &seals, &eager());
        let path = folder.join(name(3));
        let before = std::fs::metadata(&path).unwrap().modified().unwrap();
        flip(&path, 150_000);
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(before)
            .unwrap();
        // by its length and time it is still what was found sound
        assert_eq!(check_files(&folder, &seals, &eager()), Done::default());
        assert_eq!(seals.mask(), 0b1000);
        // read again (due), it is not
        let scrub = Manner {
            signed: Signed::Off,
            scrub_every: Some(Duration::ZERO),
            quiet_from: Duration::ZERO,
            wait: &|| false,
            rate: u64::MAX,
        };
        let done = check_files(&folder, &seals, &scrub);
        assert_eq!(seals.mask(), 0, "{:?}", done.said);
        assert!(done.said[0].contains("damaged"));
        // a seal that says another length
        pretend(&folder, 3, "LLLF", 200_000);
        write_seal(
            &seal_path(&folder, 3),
            &Seal {
                digest: [0; 32],
                size: 7,
            },
        )
        .unwrap();
        let done = check_files(&folder, &seals, &eager());
        assert!(
            done.said[0].contains("where its seal says 7"),
            "{:?}",
            done.said
        );
        std::fs::remove_dir_all(folder).unwrap();
    }

    /// A folder with file 3 sound and then damaged by a byte with its time put back (what a failing disk does), and its seals.
    fn silently_damaged(name_of_test: &str) -> (PathBuf, Seals) {
        let folder = test_folder(name_of_test);
        pretend(&folder, 3, "LLLF", 200_000);
        let seals = Seals::new();
        check_files(&folder, &seals, &eager());
        let path = folder.join(name(3));
        let before = std::fs::metadata(&path).unwrap().modified().unwrap();
        flip(&path, 150_000);
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(before)
            .unwrap();
        (folder, seals)
    }

    #[test]
    fn a_reading_again_waits_for_a_quiet_moment_until_the_file_s_last_day() {
        let (folder, seals) = silently_damaged("seal-quiet");
        let by = Some(Duration::from_secs(100));
        // from now on a quiet moment is looked for (quiet_from 0), the last day is 100 s away: the ring is at work, so the file is not read
        let busy = Manner {
            signed: Signed::Off,
            scrub_every: by,
            quiet_from: Duration::ZERO,
            wait: &|| true,
            rate: u64::MAX,
        };
        let done = check_files(&folder, &seals, &busy);
        assert!(
            !done.read && done.said.is_empty() && seals.mask() == 0b1000,
            "{:?}",
            done.said
        );
        // before its quiet-from time it is not looked at even when the ring is quiet
        let early = Manner {
            signed: Signed::Off,
            scrub_every: by,
            quiet_from: Duration::from_secs(50),
            wait: &|| false,
            rate: u64::MAX,
        };
        assert!(!check_files(&folder, &seals, &early).read);
        // at a quiet moment it is read, and the damage found
        let quiet = Manner {
            signed: Signed::Off,
            scrub_every: by,
            quiet_from: Duration::ZERO,
            wait: &|| false,
            rate: u64::MAX,
        };
        let done = check_files(&folder, &seals, &quiet);
        assert!(
            done.read && done.said[0].contains("damaged") && seals.mask() == 0,
            "{:?}",
            done.said
        );
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn on_its_last_day_a_file_is_read_whatever_the_ring_is_doing() {
        let (folder, seals) = silently_damaged("seal-forced");
        // the last day has come (every 0): the ring is at work and the reading goes on, at the rate it was given (here none)
        let forced = Manner {
            signed: Signed::Off,
            scrub_every: Some(Duration::ZERO),
            quiet_from: Duration::from_secs(3600),
            wait: &|| true,
            rate: u64::MAX,
        };
        let began = std::time::Instant::now();
        let done = check_files(&folder, &seals, &forced);
        assert!(
            done.read && done.said[0].contains("damaged") && seals.mask() == 0,
            "{:?}",
            done.said
        );
        assert!(
            began.elapsed() < Duration::from_millis(900),
            "it waited: {:?}",
            began.elapsed()
        );
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_request_that_begins_in_the_middle_of_a_reading_holds_it_for_a_moment() {
        let (folder, seals) = silently_damaged("seal-midway");
        // the first look (is it a quiet moment?) says yes; then a request begins; then it is quiet again
        let calls = std::cell::Cell::new(0_u32);
        let wait = || {
            calls.set(calls.get() + 1);
            calls.get() == 2
        };
        let manner = Manner {
            signed: Signed::Off,
            scrub_every: Some(Duration::from_secs(100)),
            quiet_from: Duration::ZERO,
            wait: &wait,
            rate: u64::MAX,
        };
        let began = std::time::Instant::now();
        let done = check_files(&folder, &seals, &manner);
        assert!(
            done.read && done.said[0].contains("damaged"),
            "{:?}",
            done.said
        );
        assert!(
            began.elapsed() >= Duration::from_millis(900) && calls.get() >= 3,
            "{:?} {} calls",
            began.elapsed(),
            calls.get()
        );
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn the_time_of_the_last_reading_is_kept_so_that_a_pc_switched_off_at_night_still_reads_again() {
        let (folder, own) = (test_folder("seal-clock"), test_folder("seal-clock-own"));
        pretend(&folder, 0, "LLLF", 100_000);
        pretend(&folder, 7, "LLLF", 100_000);
        check_files(&folder, &Seals::open(&own), &eager());
        let day = Duration::from_secs(24 * 3600);
        // read just now: not due
        let fresh = Seals::open(&own);
        assert!(!fresh.due(0, day) && !fresh.due(7, day));
        // what was kept says file 0 was read 25 hours ago and file 7 has no time (a file of an earlier version): a start again reads the clock of the PC
        let kept = own.join("verified.json");
        let mut entries: serde_json::Map<String, Value> =
            serde_json::from_str(&std::fs::read_to_string(&kept).unwrap()).unwrap();
        let ago = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            - 25 * 3600;
        entries.get_mut(&name(0)).unwrap()["checked_unix"] = json!(ago);
        entries
            .get_mut(&name(7))
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove("checked_unix");
        std::fs::write(&kept, Value::Object(entries).to_string()).unwrap();
        let reopened = Seals::open(&own);
        assert!(
            reopened.due(0, day) && !reopened.due(0, day * 2),
            "file 0 was read 25 hours ago"
        );
        assert!(!reopened.due(7, day), "no time kept: taken as read now");
        // a time in the future (a clock that was set back) is taken as now, not as never due
        let mut entries: serde_json::Map<String, Value> =
            serde_json::from_str(&std::fs::read_to_string(&kept).unwrap()).unwrap();
        entries.get_mut(&name(0)).unwrap()["checked_unix"] = json!(ago + 100 * 24 * 3600);
        std::fs::write(&kept, Value::Object(entries).to_string()).unwrap();
        assert!(!Seals::open(&own).due(0, day));
        std::fs::remove_dir_all(folder).unwrap();
        std::fs::remove_dir_all(own).unwrap();
    }

    #[test]
    fn a_start_again_trusts_what_was_kept_only_while_the_file_is_as_it_was() {
        let (folder, own) = (test_folder("seal-kept"), test_folder("seal-kept-own"));
        pretend(&folder, 0, "LLLF", 100_000);
        pretend(&folder, 7, "LLLF", 100_000);
        let seals = Seals::open(&own);
        check_files(&folder, &seals, &eager());
        let opened = Seals::open(&own);
        assert_eq!(opened.mask(), 0b1000_0001);
        let meta = std::fs::metadata(folder.join(name(0))).unwrap();
        assert!(opened.is_sound(0, meta.len(), modified_ns(&meta)));
        assert!(
            !opened.is_sound(0, meta.len() + 1, modified_ns(&meta))
                && !opened.is_sound(0, meta.len(), modified_ns(&meta) + 1)
        );
        // a file of another time is read again though it is remembered
        std::thread::sleep(Duration::from_millis(20));
        flip(&folder.join(name(7)), 50_000);
        let done = check_files(&folder, &opened, &eager());
        assert_eq!(opened.mask(), 0b1, "{:?}", done.said);
        std::fs::remove_dir_all(folder).unwrap();
        std::fs::remove_dir_all(own).unwrap();
    }

    /// The 16 files of a folder as a builder would sign them: a list made of what is there.
    fn builder_signs(folder: &Path) -> (Manifest, [u8; 32]) {
        let (secret, public) = crate::supervisor::manifest::new_key().unwrap();
        let entries: [Entry; FILES] = std::array::from_fn(|f| {
            let (digest, size) = hash_file(&folder.join(name(f)), |_| {}).unwrap();
            Entry { digest, size }
        });
        let text = crate::supervisor::manifest::sign(&secret, 1, &entries).unwrap();
        (
            crate::supervisor::manifest::verify(&text, &public).unwrap(),
            public,
        )
    }

    fn sixteen(what: &str) -> PathBuf {
        let folder = test_folder(what);
        for file in 0..FILES {
            pretend(&folder, file, "LLLF", 100_000 + 1000 * file);
        }
        folder
    }

    #[test]
    fn with_a_signed_list_a_file_is_believed_only_if_it_is_what_the_list_says_and_its_seal_alone_is_not_enough()
     {
        let folder = sixteen("seal-signed");
        let (list, _) = builder_signs(&folder);
        let held = |seals: &Seals| seals.sound_mask(&folder);
        // files that are what the list says are sealed as such and held
        let seals = Seals::new();
        let done = check_files(
            &folder,
            &seals,
            &Manner {
                signed: Signed::List(&list),
                ..eager()
            },
        );
        assert_eq!(held(&seals), 0xFFFF, "{:?}", done.said);
        assert_eq!(
            done.said
                .iter()
                .filter(|l| l.contains("is what the signed list says"))
                .count(),
            FILES
        );
        // a PC that holds the ring's secret puts another file of the same place there with a seal that agrees with it: the seals alone believe it
        pretend(&folder, 5, "another", 100_000 + 1000 * 5);
        let (digest, size) = hash_file(&folder.join(name(5)), |_| {}).unwrap();
        write_seal(&seal_path(&folder, 5), &Seal { digest, size }).unwrap();
        let fooled = Seals::new();
        check_files(&folder, &fooled, &eager());
        assert_eq!(
            held(&fooled),
            0xFFFF,
            "a file with a seal of its own is believed by the seals alone"
        );
        // with the list it is set aside, not held, and the others are left as they were
        let strict = Seals::new();
        let done = check_files(
            &folder,
            &strict,
            &Manner {
                signed: Signed::List(&list),
                ..eager()
            },
        );
        assert_eq!(held(&strict), !(1 << 5), "{:?}", done.said);
        assert!(
            done.said.iter().any(|l| l.contains(&name(5))
                && l.contains("not the file the signed list says")
                && l.contains("set aside")),
            "{:?}",
            done.said
        );
        assert!(
            folder.join(format!("{}.damaged", name(5))).exists()
                && !folder.join(name(5)).exists()
                && !seal_path(&folder, 5).exists()
        );
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_file_found_sound_before_the_list_is_set_aside_when_it_is_not_the_listed_one_without_being_read_again()
     {
        let folder = sixteen("seal-signed-late");
        let (list, _) = builder_signs(&folder);
        let seals = Seals::new();
        check_files(&folder, &seals, &eager());
        assert_eq!(seals.sound_mask(&folder), 0xFFFF);
        // file 9 is changed (its length too) and sealed again by the seals' own rule, as a new bundle written over an old one
        std::thread::sleep(Duration::from_millis(2100));
        pretend(&folder, 9, "another", 100_000 + 1000 * 9 + 7);
        check_files(&folder, &seals, &eager());
        assert_eq!(seals.sound_mask(&folder), 0xFFFF);
        let done = check_files(
            &folder,
            &seals,
            &Manner {
                signed: Signed::List(&list),
                ..eager()
            },
        );
        assert!(
            !done.read,
            "what was found sound is not read again to be refused: {:?}",
            done.said
        );
        assert_eq!(seals.sound_mask(&folder), !(1 << 9));
        assert!(folder.join(format!("{}.damaged", name(9))).exists());
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_file_that_is_not_the_listed_length_or_contents_is_told_which_and_the_list_wins_over_a_wrong_seal()
     {
        let folder = sixteen("seal-signed-why");
        let (list, _) = builder_signs(&folder);
        // 3 is cut short in the middle of its body (still whole as far as its header and end go): its length is not the list's; 4 has a byte changed
        let mut bytes = std::fs::read(folder.join(name(3))).unwrap();
        bytes.drain(2000..2010);
        std::fs::write(folder.join(name(3)), bytes).unwrap();
        flip(&folder.join(name(4)), 3000);
        // 6 is as listed but its seal says another thing (a seal is only a note of what the list says)
        write_seal(
            &seal_path(&folder, 6),
            &Seal {
                digest: [7; 32],
                size: 5,
            },
        )
        .unwrap();
        let seals = Seals::new();
        let done = check_files(
            &folder,
            &seals,
            &Manner {
                signed: Signed::List(&list),
                ..eager()
            },
        );
        assert_eq!(
            seals.sound_mask(&folder),
            !(1 << 3) & !(1 << 4),
            "{:?}",
            done.said
        );
        assert!(
            done.said
                .iter()
                .any(|l| l.contains(&name(3)) && l.contains("bytes where it says")),
            "{:?}",
            done.said
        );
        assert!(
            done.said
                .iter()
                .any(|l| l.contains(&name(4)) && l.contains("its contents are not what it says")),
            "{:?}",
            done.said
        );
        assert_eq!(
            read_seal(&seal_path(&folder, 6)).unwrap().size,
            std::fs::metadata(folder.join(name(6))).unwrap().len()
        );
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn with_a_builder_but_no_list_nothing_is_held_and_everything_is_read_when_one_comes() {
        let folder = sixteen("seal-signed-missing");
        let (list, _) = builder_signs(&folder);
        let seals = Seals::new();
        check_files(&folder, &seals, &eager());
        assert_eq!(seals.sound_mask(&folder), 0xFFFF);
        let done = check_files(
            &folder,
            &seals,
            &Manner {
                signed: Signed::Missing,
                ..eager()
            },
        );
        assert_eq!((seals.mask(), done.read), (0, false));
        let done = check_files(
            &folder,
            &seals,
            &Manner {
                signed: Signed::List(&list),
                ..eager()
            },
        );
        assert_eq!((seals.sound_mask(&folder), done.read), (0xFFFF, true));
        std::fs::remove_dir_all(folder).unwrap();
    }
}
