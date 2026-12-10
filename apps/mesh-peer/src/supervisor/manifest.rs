//! THE SIGNED LIST OF THE NODE FILES (roadmap R1, "node files have no checksum", (c)). The seals (`seal`) keep out what a disk or a copy does to a file; they cannot keep out a PC that holds the ring's secret and gives
//! another file with a seal of its own making. A list signed by whoever built the files can: it says, for each of the 16 files, its SHA-256 and its length, and carries an Ed25519 signature that every PC checks against
//! the builder's public key, which is given to it when it joins the ring. The builder's secret key stays on the PC that builds the files (`qwen-ring-setup sign`); a PC that has only the public key and the ring's secret can
//! take the list from another PC and check it, and cannot make one.
//!
//! The list is a text of 20 lines (`HEAD`, `made`, sixteen `file NN SHA-256 LENGTH`, `builder` and the key, `signature`); the signature is over everything up to and including the `builder` line. A list with a signature of
//! another key, or with a line changed, added, left out or in another order, is refused.
use super::plan::FILES;
use ring::rand::SystemRandom;
use ring::signature::{self, Ed25519KeyPair, KeyPair, UnparsedPublicKey};
use sha2::{Digest, Sha256};
use std::io;
use std::path::Path;

/// Where the list is kept, in the folder of the node files.
pub const NAME: &str = "node-files.manifest";
/// The longest a list may be: the real one is about 1.3 KB.
pub const LONGEST: usize = 4096;
const HEAD: &str = "mesh-moe-files 1";

/// What the list says of one file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub digest: [u8; 32],
    pub size: u64,
}

/// A list that was found signed by the builder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    /// When the builder signed it (seconds since 1970): a newer list replaces an older one.
    pub made: u64,
    files: [Entry; FILES],
    text: String,
}

impl Manifest {
    pub fn entry(&self, file: usize) -> Entry {
        self.files[file]
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex<const N: usize>(text: &str) -> Option<[u8; N]> {
    let text = text.as_bytes();
    if text.len() != 2 * N {
        return None;
    }
    let digit = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    let mut out = [0_u8; N];
    for (i, pair) in text.chunks(2).enumerate() {
        out[i] = digit(pair[0])? << 4 | digit(pair[1])?;
    }
    Some(out)
}

/// A new key of a builder: the secret half (PKCS#8, to be kept by whoever builds the files) and the public half (what every PC of the ring is given).
pub fn new_key() -> io::Result<(Vec<u8>, [u8; 32])> {
    let document = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new())
        .map_err(|_| io::Error::other("no key could be made"))?;
    let public = public_of(document.as_ref()).map_err(io::Error::other)?;
    Ok((document.as_ref().to_vec(), public))
}

/// The public half of a builder's secret key.
pub fn public_of(pkcs8: &[u8]) -> Result<[u8; 32], String> {
    let pair =
        Ed25519KeyPair::from_pkcs8(pkcs8).map_err(|_| "this is not a builder's key".to_string())?;
    pair.public_key()
        .as_ref()
        .try_into()
        .map_err(|_| "a public key of another length".to_string())
}

/// The builder's key as text: 64 hexadecimal digits.
pub fn key_text(public: &[u8; 32]) -> String {
    hex(public)
}

pub fn parse_key(text: &str) -> Result<[u8; 32], String> {
    unhex(text.trim()).ok_or_else(|| "a builder's key is 64 hexadecimal digits".to_string())
}

/// A short name of a builder's key, to be shown and compared by eye: the first 16 digits of the SHA-256 of the key.
pub fn fingerprint(public: &[u8; 32]) -> String {
    hex(&Sha256::digest(public)[..8])
}

fn body(made: u64, files: &[Entry; FILES], builder: &[u8; 32]) -> String {
    let mut text = format!("{HEAD}\nmade {made}\n");
    for (i, e) in files.iter().enumerate() {
        text.push_str(&format!("file {i:02} {} {}\n", hex(&e.digest), e.size));
    }
    text.push_str(&format!("builder {}\n", hex(builder)));
    text
}

/// The list of these files, signed with the builder's secret key.
pub fn sign(pkcs8: &[u8], made: u64, files: &[Entry; FILES]) -> Result<String, String> {
    let pair =
        Ed25519KeyPair::from_pkcs8(pkcs8).map_err(|_| "this is not a builder's key".to_string())?;
    if let Some(i) = files.iter().position(|e| e.size == 0) {
        return Err(format!("file {i:02} is empty"));
    }
    let public: [u8; 32] = pair
        .public_key()
        .as_ref()
        .try_into()
        .map_err(|_| "a public key of another length".to_string())?;
    let mut text = body(made, files, &public);
    let signature = pair.sign(text.as_bytes());
    text.push_str(&format!("signature {}\n", hex(signature.as_ref())));
    Ok(text)
}

/// The list in `text` if it is whole and signed by the builder whose public key is `builder`; why not otherwise.
pub fn verify(text: &str, builder: &[u8; 32]) -> Result<Manifest, String> {
    if text.len() > LONGEST {
        return Err("it is too long to be the list of the files".into());
    }
    // a list that was carried by a system that changes line ends is the same list
    let text = text.replace("\r\n", "\n");
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    if lines.len() != 3 + FILES + 1 || !lines.iter().all(|l| l.ends_with('\n')) {
        return Err("it does not have the lines of a list of the files".into());
    }
    let word = |line: &str, name: &str| -> Result<String, String> {
        let rest = line
            .trim_end_matches('\n')
            .strip_prefix(name)
            .and_then(|r| r.strip_prefix(' '))
            .ok_or(format!("a line does not begin with {name:?}"))?;
        Ok(rest.to_string())
    };
    if lines[0] != format!("{HEAD}\n") {
        return Err("it is not a list of the files of this version".into());
    }
    let made: u64 = word(lines[1], "made")?
        .parse()
        .map_err(|_| "the time it was made is not a number")?;
    let mut files = [Entry {
        digest: [0; 32],
        size: 0,
    }; FILES];
    for (i, entry) in files.iter_mut().enumerate() {
        let said = word(lines[2 + i], "file")?;
        let mut words = said.split(' ');
        if words.next() != Some(format!("{i:02}").as_str()) {
            return Err(format!("line {} is not the entry of file {i:02}", 3 + i));
        }
        let digest = words.next().and_then(unhex::<32>).ok_or(format!(
            "the digest of file {i:02} is not 64 hexadecimal digits"
        ))?;
        let size: u64 = words
            .next()
            .and_then(|s| s.parse().ok())
            .filter(|&s| s > 0)
            .ok_or(format!("the length of file {i:02} is not a number"))?;
        if words.next().is_some() {
            return Err(format!(
                "the entry of file {i:02} has more than a digest and a length"
            ));
        }
        *entry = Entry { digest, size };
    }
    let signer = unhex::<32>(&word(lines[2 + FILES], "builder")?)
        .ok_or("the builder's key in the list is not 64 hexadecimal digits")?;
    if &signer != builder {
        return Err(format!(
            "it is signed by another builder (key {}), not by this ring's (key {})",
            fingerprint(&signer),
            fingerprint(builder)
        ));
    }
    let signature = unhex::<64>(&word(lines[3 + FILES], "signature")?)
        .ok_or("the signature is not 128 hexadecimal digits")?;
    let signed: String = lines[..3 + FILES].concat();
    UnparsedPublicKey::new(&signature::ED25519, builder)
        .verify(signed.as_bytes(), &signature)
        .map_err(|_| {
            "the signature is not the builder's: the list was changed or made by another"
                .to_string()
        })?;
    Ok(Manifest { made, files, text })
}

/// The list kept in `folder`: none if there is none, why not if there is one that is not signed by `builder`.
pub fn read(folder: &Path, builder: &[u8; 32]) -> Result<Option<Manifest>, String> {
    let path = folder.join(NAME);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let text = String::from_utf8(bytes).map_err(|_| format!("{}: not text", path.display()))?;
    verify(&text, builder)
        .map(Some)
        .map_err(|why| format!("{}: {why}", path.display()))
}

/// Keeps a list in `folder`, whole or not at all.
pub fn keep(folder: &Path, text: &str) -> io::Result<()> {
    let part = folder.join(format!("{NAME}.part"));
    std::fs::write(&part, text)?;
    std::fs::rename(part, folder.join(NAME))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files() -> [Entry; FILES] {
        std::array::from_fn(|i| Entry {
            digest: Sha256::digest([i as u8]).into(),
            size: 1000 + i as u64,
        })
    }

    fn made() -> (Vec<u8>, [u8; 32], String) {
        let (secret, public) = new_key().unwrap();
        let text = sign(&secret, 1_800_000_000, &files()).unwrap();
        (secret, public, text)
    }

    #[test]
    fn a_list_signed_by_the_builder_reads_back_with_every_entry() {
        let (secret, public, text) = made();
        assert_eq!(public_of(&secret).unwrap(), public);
        let list = verify(&text, &public).unwrap();
        assert_eq!(list.made, 1_800_000_000);
        assert!((0..FILES).all(|i| list.entry(i) == files()[i]));
        assert_eq!(list.text(), text);
        assert_eq!(text.lines().count(), 20);
        assert!(text.len() < LONGEST / 2, "{} bytes", text.len());
        // the same text carried with Windows line ends
        assert_eq!(
            verify(&text.replace('\n', "\r\n"), &public)
                .unwrap()
                .entry(7),
            files()[7]
        );
    }

    #[test]
    fn a_list_changed_in_any_line_is_refused() {
        let (_, public, text) = made();
        for (n, line) in text.lines().enumerate().take(19) {
            let mut other = line.to_string();
            let at = other.len() - 1;
            other.replace_range(at.., if other.ends_with('1') { "2" } else { "1" });
            let changed: Vec<String> = text
                .lines()
                .enumerate()
                .map(|(i, l)| if i == n { other.clone() } else { l.to_string() })
                .collect();
            let changed = changed.join("\n") + "\n";
            assert!(
                verify(&changed, &public).is_err(),
                "line {} changed: {changed}",
                n + 1
            );
        }
    }

    #[test]
    fn a_list_cut_added_to_or_put_in_another_order_is_refused() {
        let (_, public, text) = made();
        let lines: Vec<&str> = text.lines().collect();
        assert!(verify(&lines[..19].join("\n"), &public).is_err());
        assert!(verify(&(lines[..19].join("\n") + "\n"), &public).is_err());
        assert!(verify(&(text.clone() + "file 16 00 1\n"), &public).is_err());
        assert!(verify(&(text.clone() + "\n"), &public).is_err());
        let mut swapped = lines.clone();
        swapped.swap(4, 5);
        assert!(verify(&(swapped.join("\n") + "\n"), &public).is_err());
        assert!(verify("", &public).is_err());
        assert!(verify(&"x".repeat(LONGEST + 1), &public).is_err());
        // a signature of the right shape that is not the builder's
        let wrong = format!("signature {}", "0".repeat(128));
        let mut bad = lines.clone();
        bad[19] = &wrong;
        assert!(
            verify(&(bad.join("\n") + "\n"), &public)
                .unwrap_err()
                .contains("signature")
        );
    }

    #[test]
    fn a_list_signed_by_another_builder_is_refused_even_if_whole() {
        let (_, _, text) = made();
        let (_, other) = new_key().unwrap();
        let why = verify(&text, &other).unwrap_err();
        assert!(
            why.contains("another builder") && why.contains(&fingerprint(&other)),
            "{why}"
        );
        // a list that names the ring's builder but was signed by another key is refused by its signature
        let (secret2, _) = new_key().unwrap();
        let (_, public, _) = made();
        let forged = {
            let body_text = body(1, &files(), &public);
            let pair = Ed25519KeyPair::from_pkcs8(&secret2).unwrap();
            format!(
                "{body_text}signature {}\n",
                hex(pair.sign(body_text.as_bytes()).as_ref())
            )
        };
        assert!(verify(&forged, &public).unwrap_err().contains("signature"));
    }

    #[test]
    fn an_empty_file_is_not_signed_and_a_key_that_is_not_one_is_told() {
        let (secret, _) = new_key().unwrap();
        let mut f = files();
        f[3].size = 0;
        assert!(sign(&secret, 1, &f).unwrap_err().contains("03"));
        assert!(sign(b"not a key", 1, &files()).is_err() && public_of(b"x").is_err());
        let (_, public) = new_key().unwrap();
        assert_eq!(parse_key(&key_text(&public)).unwrap(), public);
        assert_eq!(fingerprint(&public).len(), 16);
        assert!(parse_key("abc").is_err() && parse_key(&"g".repeat(64)).is_err());
    }

    #[test]
    fn a_list_is_kept_whole_and_read_back_and_one_that_does_not_verify_is_told() {
        let dir = super::super::files::test_folder("manifest");
        let (_, public, text) = made();
        assert_eq!(read(&dir, &public), Ok(None));
        keep(&dir, &text).unwrap();
        assert_eq!(read(&dir, &public).unwrap().unwrap().made, 1_800_000_000);
        assert!(!dir.join(format!("{NAME}.part")).exists());
        let (_, other) = new_key().unwrap();
        assert!(read(&dir, &other).unwrap_err().contains("another builder"));
        std::fs::write(dir.join(NAME), "garbage").unwrap();
        assert!(read(&dir, &public).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
