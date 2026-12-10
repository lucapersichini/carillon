//! SAVED CONVERSATIONS, SEALED ON DISK (roadmap R1). A node's saved conversation holds its share of the model's keys, values and states for a text (as readable as the text) and the text's token ids. The file is written
//! through `Sealer` and read through `Opener`: AES-256-GCM over chunks of 1 MiB, so that nothing of a conversation is on disk in the clear, a changed, cut, reordered or swapped file is refused, and no whole file is held in memory.
//!
//! The key of a file comes from the ring's secret, a fresh random salt of the file and a `context` the caller gives (the save's name and this node's place), so a file moved under another name or to another place is refused,
//! and no two files share a key (the nonce of a chunk is its number: it cannot repeat under one key). A copy of the file taken without the secret says nothing; **whoever holds the ring's secret and the file can read it**, and the secret
//! is kept on the same disk (owner-only): this keeps out copies, backups and files moved to other PCs, **not a person who has the whole disk** (that is the disk encryption's work).
//!
//! The file: `MSAVE1\0\0`, the chunk's length (4 bytes), the salt (32 bytes), then the chunks, each sealed with the tag after it. Every chunk but the last holds `CHUNK` bytes; the last holds fewer (none, when the text is a whole number of
//! chunks) and its nonce says it is the last, so a file cut at a chunk's end is refused.
use ring::{aead, hkdf};
use std::io::{self, Read, Write};

/// What the file begins with.
const MAGIC: &[u8; 8] = b"MSAVE1\0\0";
/// The bytes a chunk holds (all but the last).
pub const CHUNK: usize = 1 << 20;
const TAG: usize = 16;
const SALT: usize = 32;
const HEAD: usize = 8 + 4 + SALT;

struct Len(usize);

impl hkdf::KeyType for Len {
    fn len(&self) -> usize {
        self.0
    }
}

fn refused(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

/// The key every file's key is made from, from the ring's secret.
pub fn master(secret: &[u8; 32]) -> [u8; 32] {
    let mut out = [0; 32];
    hkdf::Salt::new(hkdf::HKDF_SHA256, b"mesh-moe saved conversations 1")
        .extract(secret)
        .expand(&[b"master"], Len(32))
        .and_then(|okm| okm.fill(&mut out))
        .expect("32 bytes of a SHA-256 HKDF");
    out
}

fn file_key(master: &[u8; 32], salt: &[u8; SALT], context: &[u8]) -> aead::LessSafeKey {
    let mut key = [0; 32];
    let length = (context.len() as u64).to_le_bytes();
    hkdf::Salt::new(hkdf::HKDF_SHA256, salt)
        .extract(master)
        .expand(&[b"file", &length, context], Len(32))
        .and_then(|okm| okm.fill(&mut key))
        .expect("32 bytes of a SHA-256 HKDF");
    aead::LessSafeKey::new(aead::UnboundKey::new(&aead::AES_256_GCM, &key).expect("a 32-byte key"))
}

/// The nonce of chunk `number`: its number, and whether it is the last.
fn nonce(number: u64, last: bool) -> aead::Nonce {
    let mut n = [0; 12];
    n[..8].copy_from_slice(&number.to_le_bytes());
    n[8] = u8::from(last);
    aead::Nonce::assume_unique_for_key(n)
}

/// A writer that seals what is written to it and passes it to `out`; `finish` writes the last chunk and gives `out` back.
pub struct Sealer<W: Write> {
    out: W,
    key: aead::LessSafeKey,
    head: [u8; HEAD],
    number: u64,
    plain: Vec<u8>,
    begun: bool,
}

impl<W: Write> Sealer<W> {
    pub fn new(out: W, master: &[u8; 32], context: &[u8]) -> io::Result<Sealer<W>> {
        let mut salt = [0; SALT];
        getrandom::fill(&mut salt).map_err(|e| io::Error::other(e.to_string()))?;
        let mut head = [0; HEAD];
        head[..8].copy_from_slice(MAGIC);
        head[8..12].copy_from_slice(&(CHUNK as u32).to_le_bytes());
        head[12..].copy_from_slice(&salt);
        Ok(Sealer {
            out,
            key: file_key(master, &salt, context),
            head,
            number: 0,
            plain: Vec::with_capacity(CHUNK),
            begun: false,
        })
    }

    fn put(&mut self, last: bool) -> io::Result<()> {
        if !self.begun {
            self.out.write_all(&self.head)?;
            self.begun = true;
        }
        let tag = self
            .key
            .seal_in_place_separate_tag(
                nonce(self.number, last),
                aead::Aad::from(self.head),
                &mut self.plain,
            )
            .map_err(|_| refused("a chunk could not be sealed"))?;
        self.out.write_all(&self.plain)?;
        self.out.write_all(tag.as_ref())?;
        self.number += 1;
        self.plain.clear();
        Ok(())
    }

    /// Writes the last chunk (and the beginning, if nothing was written) and gives the writer back, flushed.
    pub fn finish(mut self) -> io::Result<W> {
        if self.plain.len() == CHUNK {
            self.put(false)?;
        }
        self.put(true)?;
        self.out.flush()?;
        Ok(self.out)
    }
}

impl<W: Write> Write for Sealer<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut left = bytes;
        while !left.is_empty() {
            // a full chunk is sealed only when more follows: the last chunk is always less than a full one
            if self.plain.len() == CHUNK {
                self.put(false)?;
            }
            let n = left.len().min(CHUNK - self.plain.len());
            self.plain.extend_from_slice(&left[..n]);
            left = &left[n..];
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A reader that gives what `Sealer` sealed, each chunk checked before any of it is given. The end of the file is the end only after the last chunk has been checked.
pub struct Opener<R: Read> {
    input: R,
    key: aead::LessSafeKey,
    head: [u8; HEAD],
    number: u64,
    plain: Vec<u8>,
    at: usize,
    done: bool,
}

impl<R: Read> Opener<R> {
    pub fn new(mut input: R, master: &[u8; 32], context: &[u8]) -> io::Result<Opener<R>> {
        let mut head = [0; HEAD];
        input
            .read_exact(&mut head)
            .map_err(|_| refused("not a sealed saved conversation: too short"))?;
        if &head[..8] != MAGIC {
            return Err(refused("not a sealed saved conversation"));
        }
        if u32::from_le_bytes(head[8..12].try_into().expect("four bytes")) as usize != CHUNK {
            return Err(refused("a sealed saved conversation of another chunk size"));
        }
        let salt: [u8; SALT] = head[12..].try_into().expect("the salt");
        Ok(Opener {
            input,
            key: file_key(master, &salt, context),
            head,
            number: 0,
            plain: Vec::new(),
            at: 0,
            done: false,
        })
    }

    /// The next chunk, opened; false when the last one was.
    fn chunk(&mut self) -> io::Result<()> {
        let mut sealed = vec![0; CHUNK + TAG];
        let mut have = 0;
        while have < sealed.len() {
            match self.input.read(&mut sealed[have..]) {
                Ok(0) => break,
                Ok(n) => have += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        // a full chunk is not the last (the last holds less than a full one); a short one must be
        let last = have < sealed.len();
        if have < TAG {
            return Err(refused("a saved conversation cut short"));
        }
        sealed.truncate(have);
        let opened = self.key.open_in_place(nonce(self.number, last), aead::Aad::from(self.head), &mut sealed).map_err(|_| refused("a saved conversation that was changed, cut short, or is of another ring, name or place"))?;
        let n = opened.len();
        sealed.truncate(n);
        self.plain = sealed;
        self.at = 0;
        self.number += 1;
        self.done = last;
        Ok(())
    }
}

impl<R: Read> Read for Opener<R> {
    fn read(&mut self, into: &mut [u8]) -> io::Result<usize> {
        if into.is_empty() {
            return Ok(0);
        }
        while self.at == self.plain.len() {
            if self.done {
                return Ok(0);
            }
            self.chunk()?;
        }
        let n = into.len().min(self.plain.len() - self.at);
        into[..n].copy_from_slice(&self.plain[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect()
    }

    fn seal(plain: &[u8], key: &[u8; 32], context: &[u8], pieces: usize) -> Vec<u8> {
        let mut sealer = Sealer::new(Vec::new(), key, context).unwrap();
        for piece in plain.chunks(pieces.max(1)) {
            sealer.write_all(piece).unwrap();
        }
        sealer.finish().unwrap()
    }

    fn open(sealed: &[u8], key: &[u8; 32], context: &[u8]) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        Opener::new(sealed, key, context)?.read_to_end(&mut out)?;
        Ok(out)
    }

    #[test]
    fn what_was_sealed_comes_back_at_every_length_around_a_chunk() {
        let key = master(&[7; 32]);
        for len in [
            0,
            1,
            15,
            16,
            17,
            CHUNK - 1,
            CHUNK,
            CHUNK + 1,
            2 * CHUNK - 1,
            2 * CHUNK,
            2 * CHUNK + 5,
            3 * CHUNK + 123,
        ] {
            let plain = text(len);
            // written in pieces of several sizes
            for pieces in [1 << 10, 5_000, CHUNK, 3 * CHUNK] {
                let sealed = seal(&plain, &key, b"talk|0/4", pieces);
                assert_eq!(
                    open(&sealed, &key, b"talk|0/4").unwrap(),
                    plain,
                    "{len} bytes in pieces of {pieces}"
                );
                // every chunk costs a tag; the head once; a whole number of chunks costs one chunk more (the last is empty)
                assert_eq!(sealed.len(), HEAD + len + TAG * (len / CHUNK + 1));
            }
        }
    }

    #[test]
    fn nothing_of_the_text_is_in_the_file_and_two_files_of_one_text_differ() {
        let key = master(&[7; 32]);
        let plain = vec![b'A'; 3 * CHUNK + 7];
        let (a, b) = (
            seal(&plain, &key, b"x", 4096),
            seal(&plain, &key, b"x", 4096),
        );
        assert_ne!(a, b, "a fresh salt each time");
        assert!(
            !a.windows(64).any(|w| w.iter().all(|&c| c == b'A')),
            "the text shows through"
        );
    }

    #[test]
    fn a_changed_byte_anywhere_a_cut_and_trailing_bytes_are_refused() {
        let key = master(&[7; 32]);
        let plain = text(2 * CHUNK + 1000);
        let sealed = seal(&plain, &key, b"x", 1 << 16);
        // one byte flipped in the head, at each end of each chunk and in the middle of one
        for at in [
            0,
            9,
            13,
            HEAD - 1,
            HEAD,
            HEAD + 5,
            HEAD + CHUNK + TAG - 1,
            HEAD + CHUNK + TAG,
            HEAD + CHUNK,
            sealed.len() / 2,
            sealed.len() - 1,
        ] {
            let mut bad = sealed.clone();
            bad[at] ^= 1;
            assert!(
                open(&bad, &key, b"x").is_err(),
                "a flipped byte at {at} was taken"
            );
        }
        // cut anywhere, including at a chunk's end and in the head
        for cut in [
            0,
            5,
            HEAD - 1,
            HEAD,
            HEAD + 10,
            HEAD + CHUNK + TAG,
            HEAD + 2 * (CHUNK + TAG),
            sealed.len() - 1,
            sealed.len() - TAG,
        ] {
            assert!(
                open(&sealed[..cut], &key, b"x").is_err(),
                "a cut at {cut} was taken"
            );
        }
        let mut longer = sealed.clone();
        longer.extend([1, 2, 3]);
        assert!(
            open(&longer, &key, b"x").is_err(),
            "bytes after the end were taken"
        );
        assert_eq!(open(&sealed, &key, b"x").unwrap(), plain);
    }

    #[test]
    fn chunks_in_another_order_or_from_another_file_are_refused() {
        let key = master(&[7; 32]);
        let one = seal(&text(3 * CHUNK + 9), &key, b"x", 1 << 16);
        let two = seal(&text(3 * CHUNK + 9), &key, b"x", 1 << 16);
        let c = CHUNK + TAG;
        let mut swapped = one.clone();
        let (first, second) = (HEAD..HEAD + c, HEAD + c..HEAD + 2 * c);
        let (a, b) = (one[first.clone()].to_vec(), one[second.clone()].to_vec());
        swapped[first].copy_from_slice(&b);
        swapped[second].copy_from_slice(&a);
        assert!(open(&swapped, &key, b"x").is_err(), "two chunks swapped");
        // a chunk of another file of the same text, put in place
        let mut mixed = one.clone();
        mixed[HEAD + c..HEAD + 2 * c].copy_from_slice(&two[HEAD + c..HEAD + 2 * c]);
        assert!(open(&mixed, &key, b"x").is_err(), "a chunk of another file");
        // the head of another file over this one's chunks
        let mut head = one.clone();
        head[..HEAD].copy_from_slice(&two[..HEAD]);
        assert!(open(&head, &key, b"x").is_err(), "the head of another file");
    }

    #[test]
    fn another_ring_another_name_or_another_place_cannot_open_it() {
        let (key, other) = (master(&[7; 32]), master(&[8; 32]));
        let sealed = seal(&text(CHUNK + 50), &key, b"notes|2/16", 1 << 16);
        assert!(
            open(&sealed, &other, b"notes|2/16").is_err(),
            "another ring's secret"
        );
        assert!(open(&sealed, &key, b"notes|3/16").is_err(), "another place");
        assert!(open(&sealed, &key, b"other|2/16").is_err(), "another name");
        assert!(open(&sealed, &key, b"notes|2/16").is_ok());
        // a plain file, an empty one and one with another chunk size are no saved conversation
        assert!(open(b"", &key, b"x").is_err() && open(&text(500), &key, b"x").is_err());
        let mut chunk = sealed.clone();
        chunk[8] ^= 1;
        assert!(open(&chunk, &key, b"notes|2/16").is_err());
    }

    /// The cost of sealing (PERF-357): `cargo test --release -p mesh-peer --lib save_cipher::tests::cost -- --ignored --nocapture`. Memory to memory, then a file written and synced and read back, plain and sealed, five times each.
    #[test]
    #[ignore = "a measurement, not a test"]
    fn cost() {
        let key = master(&[3; 32]);
        let plain = text(256 << 20);
        let mib = |bytes: usize, t: std::time::Instant| {
            bytes as f64 / (1 << 20) as f64 / t.elapsed().as_secs_f64()
        };
        for round in 0..5 {
            let t = std::time::Instant::now();
            let mut sealer =
                Sealer::new(Vec::with_capacity(plain.len() + (1 << 20)), &key, b"cost").unwrap();
            sealer.write_all(&plain).unwrap();
            let sealed = sealer.finish().unwrap();
            let seal_rate = mib(plain.len(), t);
            let t = std::time::Instant::now();
            let mut back = Vec::with_capacity(plain.len());
            Opener::new(sealed.as_slice(), &key, b"cost")
                .unwrap()
                .read_to_end(&mut back)
                .unwrap();
            let open_rate = mib(plain.len(), t);
            assert_eq!(back.len(), plain.len());
            let dir = std::env::temp_dir().join(format!("save-cipher-cost-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let (plain_path, sealed_path) = (dir.join("plain"), dir.join("sealed"));
            let t = std::time::Instant::now();
            {
                let mut file = std::fs::File::create(&plain_path).unwrap();
                file.write_all(&plain).unwrap();
                file.sync_all().unwrap();
            }
            let plain_write = mib(plain.len(), t);
            let t = std::time::Instant::now();
            {
                let mut sealer =
                    Sealer::new(std::fs::File::create(&sealed_path).unwrap(), &key, b"cost")
                        .unwrap();
                sealer.write_all(&plain).unwrap();
                sealer.finish().unwrap().sync_all().unwrap();
            }
            let sealed_write = mib(plain.len(), t);
            let t = std::time::Instant::now();
            let mut got = Vec::with_capacity(plain.len());
            std::fs::File::open(&plain_path)
                .unwrap()
                .read_to_end(&mut got)
                .unwrap();
            let plain_read = mib(plain.len(), t);
            let t = std::time::Instant::now();
            let mut got = Vec::with_capacity(plain.len());
            Opener::new(std::fs::File::open(&sealed_path).unwrap(), &key, b"cost")
                .unwrap()
                .read_to_end(&mut got)
                .unwrap();
            let sealed_read = mib(plain.len(), t);
            std::fs::remove_dir_all(dir).unwrap();
            println!(
                "round {round}: in memory seal {seal_rate:.0} MiB/s open {open_rate:.0} MiB/s | file written+synced: plain {plain_write:.0} sealed {sealed_write:.0} MiB/s | file read: plain {plain_read:.0} sealed {sealed_read:.0} MiB/s"
            );
        }
    }

    #[test]
    fn it_works_as_the_writer_and_the_reader_of_a_file_on_disk() {
        let dir = std::env::temp_dir().join(format!("save-cipher-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, key, plain) = (dir.join("a.talk"), master(&[1; 32]), text(2 * CHUNK + 31));
        let mut sealer =
            Sealer::new(std::fs::File::create(&path).unwrap(), &key, b"a|0/2").unwrap();
        sealer.write_all(&plain).unwrap();
        sealer.finish().unwrap().sync_all().unwrap();
        let mut got = Vec::new();
        Opener::new(
            std::io::BufReader::new(std::fs::File::open(&path).unwrap()),
            &key,
            b"a|0/2",
        )
        .unwrap()
        .read_to_end(&mut got)
        .unwrap();
        assert_eq!(got, plain);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
