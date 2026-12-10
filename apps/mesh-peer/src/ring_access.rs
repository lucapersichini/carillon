//! Who may take part in a ring and who may ask it (roadmap step R1): the secret its nodes share, the lines its conversation port takes, the names and files of what it saves.
use std::io::{self, BufRead, Read, Write};
use std::net::IpAddr;
use std::path::{Path, PathBuf};

/// The key of a ring whose nodes are all on this PC and were given no secret. It is in the source, so it is no secret: it is never used where a datagram could leave the PC.
const LOCAL_ONLY: [u8; 32] = [0x42; 32];

fn this_pc(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<IpAddr>()
            .is_ok_and(|address| address.is_loopback())
}

fn hexadecimal(text: &str) -> Result<[u8; 32], String> {
    let wrong = || "a ring's secret is 64 hexadecimal digits (32 bytes)".to_string();
    if text.len() != 64 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(wrong());
    }
    let mut secret = [0_u8; 32];
    for (i, byte) in secret.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16).map_err(|_| wrong())?;
    }
    Ok(secret)
}

/// The address a node listens on when none is asked for: all of this PC's, but only its own when the ring was given no secret and the node's address is one of this PC's.
pub fn listens_on(asked: Option<String>, with_secret: bool, own_host: Option<&str>) -> String {
    asked.unwrap_or_else(|| match own_host {
        _ if with_secret => "0.0.0.0".to_string(),
        Some(host) if this_pc(host) => host.to_string(),
        Some(_) => "0.0.0.0".to_string(),
        None => "127.0.0.1".to_string(),
    })
}

/// The secret the nodes of a ring share: `given` on the command line (which other programs of the PC can read in the list of processes) or the content of `file`. Without either, only a ring whose `addresses` (every
/// node's, and the one this node listens on) are all this PC's may start.
pub fn secret(
    given: Option<&str>,
    file: Option<&Path>,
    addresses: &[String],
) -> Result<[u8; 32], String> {
    match (given, file) {
        (Some(_), Some(_)) => Err("--secret or --secret-file, not both".into()),
        (Some(text), None) => hexadecimal(text),
        (None, Some(file)) => {
            let text = std::fs::read_to_string(file)
                .map_err(|e| format!("--secret-file {}: {e}", file.display()))?;
            hexadecimal(text.trim())
        }
        (None, None) => match addresses.iter().find(|address| !this_pc(address)) {
            None => Ok(LOCAL_ONLY),
            Some(address) => Err(format!(
                "{address} reaches beyond this PC: give the ring a secret (--secret-file FILE, 64 hexadecimal digits, the same on every node)"
            )),
        },
    }
}

/// The longest line the conversation port takes: a conversation of the model's longest context is under 2 MB of token ids, and several fit in one request.
pub const LONGEST_REQUEST: usize = 32 << 20;

/// What a connection to the conversation port brought next.
#[derive(Debug, PartialEq, Eq)]
pub enum Request {
    /// A line that begins an object: the ring reads it.
    Line(String),
    /// The program closed the connection, or it broke.
    End,
    /// Not a request: the connection is to be told and closed.
    Refused(&'static str),
}

/// The next request of a connection to the conversation port. A request is one line holding a JSON object, so a line that does not begin one ends the connection: what a web page can have a browser send to such a
/// port begins with the line of an HTTP request, which is not one, and so nothing of it reaches the ring (PERF-347 ran such a body). Empty lines are passed over.
pub fn next_request(reader: &mut impl BufRead, longest: usize) -> Request {
    loop {
        let mut line = Vec::new();
        match Read::take(&mut *reader, longest as u64 + 1).read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => return Request::End,
            Ok(_) => {}
        }
        if line.last() == Some(&b'\n') {
            line.pop();
        } else if line.len() > longest {
            return Request::Refused("a request line is too long");
        }
        let Ok(text) = String::from_utf8(line) else {
            return Request::Refused("a request is a line of UTF-8");
        };
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        if !text.starts_with('{') {
            return Request::Refused(
                "a request is one JSON object a line: the connection is closed",
            );
        }
        return Request::Line(text.to_string());
    }
}

/// What a port that has the PC's key answers a connection whose first line is not the key.
pub const NEEDS_KEY: &str = "this port takes the PC's key first: a line {\"key\": \"64 hexadecimal digits\"}, the key being in the file the supervisor and the interface read";
/// What it answers a key that is not the PC's.
pub const WRONG_KEY: &str = "this is not the PC's key";

/// Where this user's programs keep the PC's key unless told another file: `%LOCALAPPDATA%\mesh-moe\local-key` on Windows, `$XDG_DATA_HOME/mesh-moe/local-key` (else `~/.local/share/mesh-moe/local-key`) elsewhere. `None`
/// where the system names no such folder.
pub fn default_key_file() -> Option<PathBuf> {
    let from = |name: &str| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let base = if cfg!(windows) {
        from("LOCALAPPDATA")
    } else {
        from("XDG_DATA_HOME").or_else(|| from("HOME").map(|h| h.join(".local").join("share")))
    };
    base.map(|b| b.join("mesh-moe").join("local-key"))
}

fn key_of(text: &str, file: &Path) -> io::Result<String> {
    let text = text.trim();
    if hexadecimal(text).is_err() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{} does not hold the PC's key (64 hexadecimal digits); delete it to have another made",
                file.display()
            ),
        ));
    }
    Ok(text.to_ascii_lowercase())
}

/// The PC's key, 64 hexadecimal digits: what `file` holds, or, if there is no such file, a key of 32 random bytes made there, readable by its owner alone where the system has such rights (Unix; on Windows the file
/// takes the rights of the folder it is in, which for the default is the user's own). It is written beside and linked into place, so that programs starting at once end with one key and none reads half of it.
pub fn local_key(file: &Path) -> io::Result<String> {
    let read = || -> io::Result<String> {
        // a program that has just made it may not have it all there for a moment
        for _ in 0..40 {
            match std::fs::read_to_string(file) {
                Ok(text) if !text.trim().is_empty() => return key_of(&text, file),
                Ok(_) => std::thread::sleep(std::time::Duration::from_millis(50)),
                Err(e) => return Err(e),
            }
        }
        key_of("", file)
    };
    match std::fs::metadata(file) {
        Ok(_) => return read(),
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        Err(_) => {}
    }
    if let Some(folder) = file.parent().filter(|f| !f.as_os_str().is_empty()) {
        private_folder(folder)?;
    }
    let mut bytes = [0_u8; 32];
    getrandom::fill(&mut bytes)
        .map_err(|e| io::Error::other(format!("the system gave no random bytes: {e}")))?;
    let made: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    let mut beside = file.as_os_str().to_owned();
    // a name of its own, even among threads of one program (the first digits of the key it would be)
    beside.push(format!(".{}.new", &made[..12]));
    let beside = PathBuf::from(beside);
    {
        let mut out = private_file(&beside)?;
        out.write_all(made.as_bytes())?;
        out.sync_all()?;
    }
    let linked = std::fs::hard_link(&beside, file);
    let _ = std::fs::remove_file(&beside);
    match linked {
        Ok(()) => Ok(made),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => read(),
        Err(e) => Err(e),
    }
}

/// The key a line offers, if the line is a login: an object that holds a `key` of 64 hexadecimal digits and nothing else (`{"key": "..."}`, with any spaces). Nothing longer than a login is looked at.
pub fn login(line: &str) -> Option<String> {
    if line.len() > 200 {
        return None;
    }
    let compact: String = line.chars().filter(|c| !c.is_whitespace()).collect();
    let key = compact.strip_prefix("{\"key\":\"")?.strip_suffix("\"}")?;
    hexadecimal(key).ok()?;
    Some(key.to_ascii_lowercase())
}

/// Whether two keys are the same, in a time that does not tell how much of them agrees.
pub fn same_key(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0_u8, |all, (x, y)| all | (x ^ y))
            == 0
}

/// What a port does with the first lines of a connection: with a key, a connection is at first not `ready`; its first line must be a login with the right key (`Ok(true)`: it was, and is not a request), and a request
/// before that is `Err`. Without a key every line is a request, except a login, which is left out (`Ok(true)`) so that a program that offers its key to a port without one is not refused.
pub fn greeting(line: &str, key: Option<&str>, ready: &mut bool) -> Result<bool, &'static str> {
    match (key, login(line)) {
        (None, Some(_)) => Ok(true),
        (None, None) => Ok(false),
        (Some(key), Some(given)) if same_key(key, &given) => {
            *ready = true;
            Ok(true)
        }
        (Some(_), Some(_)) => Err(WRONG_KEY),
        (Some(_), None) if !*ready => Err(NEEDS_KEY),
        (Some(_), None) => Ok(false),
    }
}

/// Ends a connection that was refused, after the words that said why were written: the writing end is closed and what the other side has already sent is read and dropped, for a second at most. A connection closed with lines of the other
/// side still unread is reset, and on Windows a reset takes the words not yet read with it: the program would be told "connection reset" and not why.
pub fn end_refused(stream: &std::net::TcpStream) {
    let _ = (&*stream).flush();
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(250)));
    let until = std::time::Instant::now() + std::time::Duration::from_secs(1);
    let mut sink = [0_u8; 4096];
    while std::time::Instant::now() < until && matches!((&*stream).read(&mut sink), Ok(n) if n > 0)
    {
    }
}

/// Whether a conversation may be saved under `name`: 1 to 64 letters, digits, `-` or `_`, so that it names a file in the nodes' folder and nothing else.
pub fn save_name(name: &[u8]) -> bool {
    (1..=64).contains(&name.len())
        && name
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

/// Makes the folder of saved conversations, closed to other users where the system has such rights (Unix; on Windows a folder takes those of the one it is in).
pub fn private_folder(path: &Path) -> io::Result<()> {
    let mut folder = std::fs::DirBuilder::new();
    folder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut folder, 0o700);
    folder.create(path)
}

/// Creates (or empties) a file of a saved conversation, readable by its owner alone where the system has such rights.
pub fn private_file(path: &Path) -> io::Result<std::fs::File> {
    let mut how = std::fs::OpenOptions::new();
    how.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut how, 0o600);
    how.open(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hosts(list: &[&str]) -> Vec<String> {
        list.iter().map(|h| h.to_string()).collect()
    }

    #[test]
    fn a_ring_of_other_pcs_needs_a_secret() {
        let here = hosts(&["127.0.0.1", "127.0.0.16", "::1", "localhost"]);
        assert_eq!(secret(None, None, &here), Ok(LOCAL_ONLY));
        let away = hosts(&["127.0.0.1", "192.0.2.10"]);
        assert!(
            secret(None, None, &away)
                .unwrap_err()
                .contains("192.0.2.10")
        );
        assert!(secret(None, None, &hosts(&["a-name"])).is_err());
        assert_eq!(secret(Some(&"ab".repeat(32)), None, &away), Ok([0xab; 32]));
        for wrong in [
            "",
            "ab",
            &"zz".repeat(32),
            &"+a".repeat(32),
            &"ab".repeat(33),
        ] {
            assert!(secret(Some(wrong), None, &here).is_err(), "{wrong}");
        }
    }

    #[test]
    fn without_a_secret_a_node_of_this_pc_listens_on_this_pc_only() {
        assert_eq!(listens_on(None, false, Some("127.0.0.3")), "127.0.0.3");
        assert_eq!(listens_on(None, false, None), "127.0.0.1");
        assert_eq!(listens_on(None, false, Some("192.0.2.10")), "0.0.0.0");
        assert_eq!(listens_on(None, true, Some("127.0.0.1")), "0.0.0.0");
        assert_eq!(
            listens_on(Some("0.0.0.0".into()), false, Some("127.0.0.1")),
            "0.0.0.0"
        );
        assert!(secret(None, None, &hosts(&["127.0.0.1", "0.0.0.0"])).is_err());
    }

    #[test]
    fn the_secret_can_come_from_a_file_and_not_from_both() {
        let file = std::env::temp_dir().join(format!("ring-secret-test-{}", std::process::id()));
        std::fs::write(&file, format!("{}\r\n", "0f".repeat(32))).unwrap();
        let away = hosts(&["192.0.2.10"]);
        assert_eq!(secret(None, Some(&file), &away), Ok([0x0f; 32]));
        assert!(secret(Some(&"ab".repeat(32)), Some(&file), &away).is_err());
        std::fs::remove_file(&file).unwrap();
        assert!(secret(None, Some(&file), &away).is_err());
    }

    fn requests(sent: &[u8], longest: usize) -> Vec<Request> {
        let mut reader = std::io::BufReader::with_capacity(7, sent);
        let mut got = Vec::new();
        loop {
            got.push(next_request(&mut reader, longest));
            if !matches!(got.last(), Some(Request::Line(_))) {
                return got;
            }
        }
    }

    #[test]
    fn the_conversation_port_takes_objects_a_line_and_nothing_of_a_web_pages_request() {
        let line = |text: &str| Request::Line(text.to_string());
        assert_eq!(
            requests(b"{\"mark\": true}\r\n\n{\"reset\": true}", 100),
            [
                line("{\"mark\": true}"),
                line("{\"reset\": true}"),
                Request::End
            ]
        );
        let page = b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: text/plain\r\n\r\n{\"quit\": true}\n";
        assert!(matches!(requests(page, 100)[..], [Request::Refused(_)]));
        assert!(matches!(
            requests(b"{\"mark\": true}\nGET /\n{\"quit\": true}\n", 100)[..],
            [Request::Line(_), Request::Refused(_)]
        ));
        assert!(matches!(
            requests(&[b'{'; 200], 100)[..],
            [Request::Refused(_)]
        ));
        assert!(matches!(
            requests(b"{\xff}\n", 100)[..],
            [Request::Refused(_)]
        ));
        let exact = [&[b'{'; 99][..], b"}\n"].concat();
        assert!(matches!(
            requests(&exact, 100)[..],
            [Request::Line(_), Request::End]
        ));
    }

    fn temp_folder(name: &str) -> PathBuf {
        let folder =
            std::env::temp_dir().join(format!("ring-key-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        folder
    }

    #[test]
    fn the_pcs_key_is_made_once_and_read_after() {
        let folder = temp_folder("made");
        let file = folder.join("deeper").join("local-key");
        let first = local_key(&file).unwrap();
        assert_eq!(first.len(), 64);
        assert!(hexadecimal(&first).is_ok());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), first);
        assert_eq!(
            local_key(&file).unwrap(),
            first,
            "the next program gets the same key"
        );
        // nothing is left beside it
        assert_eq!(
            std::fs::read_dir(file.parent().unwrap()).unwrap().count(),
            1
        );
        // a file that is not a key is not replaced
        std::fs::write(&file, "not a key").unwrap();
        assert!(
            local_key(&file)
                .unwrap_err()
                .to_string()
                .contains("does not hold the PC's key")
        );
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "not a key");
        // another key made in another file is not the same
        assert_ne!(local_key(&folder.join("other")).unwrap(), first);
        // what an editor adds is not a part of it
        std::fs::write(&file, format!("{}\r\n", "AB".repeat(32))).unwrap();
        assert_eq!(local_key(&file).unwrap(), "ab".repeat(32));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn programs_starting_at_once_end_with_one_key() {
        let folder = temp_folder("race");
        let file = folder.join("local-key");
        let got: Vec<String> = (0..8)
            .map(|_| {
                let file = file.clone();
                std::thread::spawn(move || local_key(&file).unwrap())
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect();
        assert!(got.iter().all(|k| *k == got[0]), "{got:?}");
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn the_key_is_readable_by_its_owner_alone() {
        use std::os::unix::fs::PermissionsExt;
        let folder = temp_folder("rights");
        let file = folder.join("local-key");
        local_key(&file).unwrap();
        assert_eq!(
            std::fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            std::fs::metadata(&folder).unwrap().permissions().mode() & 0o777,
            0o700
        );
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_login_is_a_line_with_the_key_and_nothing_else() {
        let key = "0123456789abcdef".repeat(4);
        assert_eq!(login(&format!("{{\"key\":\"{key}\"}}")), Some(key.clone()));
        assert_eq!(
            login(&format!("{{ \"key\" : \"{}\" }}", key.to_uppercase())),
            Some(key.clone())
        );
        for other in [
            "{\"key\": \"short\"}".to_string(),
            format!("{{\"key\":\"{key}\",\"reset\":true}}"),
            format!("{{\"reset\":true,\"key\":\"{key}\"}}"),
            format!("{{\"key\":\"{key}x\"}}"),
            format!("{{\"keys\":\"{key}\"}}"),
            "{\"append\":[1,2]}".to_string(),
            format!("{{\"key\":\"{key}\"}}{}", " ".repeat(300)),
        ] {
            assert_eq!(login(&other), None, "{other}");
        }
        assert!(same_key(&key, &key));
        assert!(!same_key(&key, &key.replace('0', "1")));
        assert!(!same_key(&key, "abc"));
    }

    #[test]
    fn a_port_with_a_key_takes_nothing_before_it_and_a_port_without_one_leaves_a_login_out() {
        let (key, other) = ("ab".repeat(32), "cd".repeat(32));
        let login_of = |k: &str| format!("{{\"key\": \"{k}\"}}");
        let mut ready = false;
        assert_eq!(
            greeting("{\"mark\":true}", Some(&key), &mut ready),
            Err(NEEDS_KEY)
        );
        assert_eq!(
            greeting(&login_of(&other), Some(&key), &mut ready),
            Err(WRONG_KEY)
        );
        assert!(!ready);
        assert_eq!(greeting(&login_of(&key), Some(&key), &mut ready), Ok(true));
        assert!(ready);
        assert_eq!(
            greeting("{\"mark\":true}", Some(&key), &mut ready),
            Ok(false)
        );
        // a wrong key later on a connection that is ready is refused too
        assert_eq!(
            greeting(&login_of(&other), Some(&key), &mut ready),
            Err(WRONG_KEY)
        );
        let mut ready = true;
        assert_eq!(greeting("{\"mark\":true}", None, &mut ready), Ok(false));
        assert_eq!(greeting(&login_of(&key), None, &mut ready), Ok(true));
    }

    #[test]
    fn a_save_name_names_a_file_and_nothing_else() {
        assert!(save_name(b"talk-1_a"));
        for wrong in [
            &b""[..],
            b"..",
            b"../x",
            b"a/b",
            b"a\\b",
            b"c:x",
            &[b'a'; 65],
            b"a.b",
        ] {
            assert!(!save_name(wrong), "{wrong:?}");
        }
    }
}
