//! The address people's programs ask the ring at, which stays the same while rings come and go: each connection is passed line by line to node 0 of the ring in force, on this PC or, through the supervisor of its
//! PC, on another (`talk`, sealed with the ring's secret). It takes this PC's connections only, with the PC's key when the door has one (a connection's first line is `{"key": "..."}`, `ring_access::greeting`; the
//! door offers the same key to a node 0 of this PC, which holds it too; another PC's supervisor offers its own PC's key to its node 0, and this one's is not sent), and only lines that begin an object
//! (`ring_access::next_request`, as the node's own port). A line `{"supervisor": "status"}` is answered here, with what the supervisor knows; `{"supervisor": "join"}` and `{"supervisor": "leave"}` change whether
//! this PC takes a place in rings (`on_supervisor`). A ring that ends with a request unanswered is said in a line of error, and the connection ends: the next ring has not read the conversation.
use super::talk;
use super::wire::Key;
use crate::ring_access::{LONGEST_REQUEST, Request, end_refused, greeting, next_request};
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Where node 0 of the ring in force takes requests: on this PC, or on another, asked through its supervisor at `at` (the supervisors' port), for the ring of number `epoch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Node {
    Here(SocketAddr),
    Far { at: SocketAddr, epoch: u64 },
}

/// What answers a line `{"supervisor": "..."}` other than the status: the word, and the line to answer with.
pub type Admin = Arc<dyn Fn(&str) -> Value + Send + Sync>;

/// A connection to node 0: the halves to write and to read by (sealed when it is on another PC), and the connection itself, to end it.
struct Link {
    to: Box<dyn Write + Send>,
    from: Box<dyn Read + Send>,
    socket: TcpStream,
}

/// How long a request waits while no ring is coming before it is told there is none. While one is coming (being formed, or the files for one arriving) it is waited for, but never more than `PATIENCES` times as
/// long in all.
pub const PATIENCE: Duration = Duration::from_secs(120);
const PATIENCES: u32 = 30;
/// What a program is told when the ring is gone with its request unanswered.
const LOST: &str = "the ring ended before the answer was complete; ask again on a new connection: a ring is formed on the PCs that are there";

pub struct Door {
    /// Where node 0 takes requests, while there is a ring whose node 0 takes them.
    node: Mutex<Option<Node>>,
    /// The key node 0 is asked with on another PC (made from the ring's secret); none: only a node 0 of this PC is asked.
    talk: Option<Key>,
    admin: Mutex<Option<Admin>>,
    /// Whether a ring is on its way.
    coming: AtomicBool,
    /// Why there is none, and what a status request is answered with.
    why: Mutex<String>,
    status: Mutex<Value>,
    /// The PC's key a program must offer first, and that the door offers node 0; none: any program of this PC may ask.
    key: Option<String>,
    /// Requests passed on and not yet answered, and when a line last went either way (none: never).
    unanswered: AtomicUsize,
    touched: Mutex<Option<Instant>>,
    patience: Duration,
}

/// Whether a line of the node ends the answer to a request.
fn ends_an_answer(line: &str) -> bool {
    serde_json::from_str::<Value>(line).is_ok_and(|v| {
        ["done", "ok", "error"]
            .iter()
            .any(|key| v.get(key).is_some())
    })
}

impl Door {
    pub fn new(patience: Duration, key: Option<String>, talk: Option<Key>) -> Arc<Door> {
        Arc::new(Door {
            node: Mutex::new(None),
            talk,
            admin: Mutex::new(None),
            coming: AtomicBool::new(false),
            why: Mutex::new("no ring yet".into()),
            status: Mutex::new(Value::Null),
            key,
            unanswered: AtomicUsize::new(0),
            touched: Mutex::new(None),
            patience,
        })
    }

    /// What answers the lines `{"supervisor": ...}` other than the status (none: they are refused).
    pub fn on_supervisor(&self, admin: Admin) {
        *self.admin.lock().expect("the door") = Some(admin);
    }

    pub fn set(&self, node: Option<Node>, coming: bool, why: &str, status: Value) {
        *self.node.lock().expect("the door") = node;
        self.coming.store(coming, Ordering::SeqCst);
        *self.why.lock().expect("the door") = why.to_string();
        *self.status.lock().expect("the door") = status;
    }

    /// Whether somebody asks the ring: a request unanswered, or a line within `idle`.
    pub fn busy(&self, idle: Duration) -> bool {
        self.unanswered.load(Ordering::SeqCst) > 0
            || self
                .touched
                .lock()
                .expect("the door")
                .is_some_and(|last| last.elapsed() < idle)
    }

    fn touch(&self) {
        *self.touched.lock().expect("the door") = Some(Instant::now());
    }

    /// A connection to node 0, offered this PC's key when it is here.
    fn link(&self, node: Node) -> io::Result<Link> {
        match node {
            Node::Here(at) => {
                let mut socket = TcpStream::connect_timeout(&at, Duration::from_secs(2))?;
                // node 0 holds the same key: the door offers it before anything else, and node 0 does not answer it
                if let Some(key) = &self.key {
                    writeln!(socket, "{{\"key\":\"{key}\"}}")?;
                }
                Ok(Link {
                    to: Box::new(socket.try_clone()?),
                    from: Box::new(socket.try_clone()?),
                    socket,
                })
            }
            Node::Far { at, epoch } => {
                let key = self
                    .talk
                    .as_ref()
                    .ok_or_else(|| io::Error::other("this door does not ask other PCs"))?;
                let (to, from, socket) = talk::open(at, key, epoch)?;
                Ok(Link {
                    to: Box::new(to),
                    from: Box::new(from),
                    socket,
                })
            }
        }
    }

    fn wait_for_node(&self) -> Result<Link, String> {
        let began = Instant::now();
        let mut without = began;
        loop {
            let node = *self.node.lock().expect("the door");
            if let Some(link) = node.and_then(|node| self.link(node).ok()) {
                return Ok(link);
            }
            if self.coming.load(Ordering::SeqCst) {
                without = Instant::now();
            }
            if without.elapsed() >= self.patience || began.elapsed() >= self.patience * PATIENCES {
                return Err(format!(
                    "there is no ring to ask: {}",
                    self.why.lock().expect("the door")
                ));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    fn connection(self: &Arc<Door>, program: TcpStream) -> std::io::Result<()> {
        let mut requests = BufReader::new(program.try_clone()?);
        let answers = Arc::new(Mutex::new(program.try_clone()?));
        let say = |value: Value| writeln!(answers.lock().expect("the program"), "{value}");
        let waiting = Arc::new(AtomicUsize::new(0));
        let mut node: Option<(Box<dyn Write + Send>, TcpStream)> = None;
        let mut ready = false;
        loop {
            let line = match next_request(&mut requests, LONGEST_REQUEST) {
                Request::Line(line) => line,
                Request::End => break,
                Request::Refused(why) => {
                    let _ = say(json!({"error": why}));
                    end_refused(&program);
                    break;
                }
            };
            // before anything is asked of the ring, and before it is waited for
            match greeting(&line, self.key.as_deref(), &mut ready) {
                Ok(true) => continue,
                Ok(false) => {}
                Err(why) => {
                    let _ = say(json!({"error": why}));
                    end_refused(&program);
                    break;
                }
            }
            if let Some(word) = serde_json::from_str::<Value>(&line).ok().and_then(|v| {
                v.get("supervisor")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            }) {
                // copied out first: a program slow to read must not hold what the supervisor writes to
                let answer = if word == "status" {
                    self.status.lock().expect("the door").clone()
                } else {
                    let admin = self.admin.lock().expect("the door").clone();
                    admin.map_or_else(
                        || json!({"error": format!("this supervisor takes no \"{word}\"")}),
                        |admin| admin(&word),
                    )
                };
                say(answer)?;
                continue;
            }
            if node.is_none() {
                let link = match self.wait_for_node() {
                    Ok(link) => link,
                    Err(why) => {
                        let _ = say(json!({"error": why}));
                        break;
                    }
                };
                let (from, answers, waiting, door) =
                    (link.from, answers.clone(), waiting.clone(), self.clone());
                std::thread::spawn(move || {
                    let mut from = BufReader::new(from);
                    let mut line = String::new();
                    while from.read_line(&mut line).is_ok_and(|n| n > 0) && line.ends_with('\n') {
                        door.touch();
                        if ends_an_answer(&line)
                            && waiting
                                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
                                    n.checked_sub(1)
                                })
                                .is_ok()
                        {
                            door.unanswered.fetch_sub(1, Ordering::SeqCst);
                        }
                        if answers
                            .lock()
                            .expect("the program")
                            .write_all(line.as_bytes())
                            .is_err()
                        {
                            break;
                        }
                        line.clear();
                    }
                    // the ring's end of the line is gone: what had no answer will have none, and the program is told so before its own end goes too
                    let unanswered = waiting.swap(0, Ordering::SeqCst);
                    door.unanswered.fetch_sub(unanswered, Ordering::SeqCst);
                    let mut program = answers.lock().expect("the program");
                    if unanswered > 0 {
                        let _ = writeln!(program, "{}", json!({"error": LOST}));
                    }
                    let _ = program.shutdown(Shutdown::Both);
                });
                node = Some((link.to, link.socket));
            }
            // counted from here: a request that waits for a ring must not keep the ring from changing into one it can be passed to
            self.touch();
            waiting.fetch_add(1, Ordering::SeqCst);
            self.unanswered.fetch_add(1, Ordering::SeqCst);
            let (to, _) = node.as_mut().expect("set above");
            // a line at a time: sealed for another PC, it leaves only when it is flushed
            if writeln!(to, "{line}").and_then(|()| to.flush()).is_err() {
                break;
            }
        }
        if let Some((_, socket)) = node {
            let _ = socket.shutdown(Shutdown::Both);
        }
        let _ = program.shutdown(Shutdown::Both);
        self.unanswered
            .fetch_sub(waiting.swap(0, Ordering::SeqCst), Ordering::SeqCst);
        Ok(())
    }

    pub fn serve(self: &Arc<Door>, listener: TcpListener) {
        let door = self.clone();
        std::thread::spawn(move || {
            for program in listener.incoming().flatten() {
                let door = door.clone();
                std::thread::spawn(move || {
                    let _ = door.connection(program);
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A node 0 of this PC that answers every request with a token and a "done", and closes at "quit". With a `key` it takes none before that key was offered, and answers a login with nothing (as the node program does).
    fn pretend_node() -> Node {
        pretend_node_with(None)
    }

    fn pretend_node_with(key: Option<&'static str>) -> Node {
        Node::Here(pretend_node_at(key))
    }

    fn pretend_node_at(key: Option<&'static str>) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                std::thread::spawn(move || {
                    let mut out = stream.try_clone().unwrap();
                    let mut ready = false;
                    for line in BufReader::new(stream).lines().map_while(Result::ok) {
                        match crate::ring_access::greeting(&line, key, &mut ready) {
                            Ok(true) => continue,
                            Ok(false) => {}
                            Err(why) => {
                                let _ = writeln!(out, "{}", json!({"error": why}));
                                // as the node program ends a refused connection
                                crate::ring_access::end_refused(&out);
                                return;
                            }
                        }
                        if line.contains("quit") {
                            return;
                        }
                        if !line.contains("slow") {
                            writeln!(out, "{{\"token\":7}}\n{{\"done\":true}}").unwrap();
                        }
                    }
                });
            }
        });
        at
    }

    fn door(patience: Duration) -> (Arc<Door>, SocketAddr) {
        keyed_door(patience, None)
    }

    fn keyed_door(patience: Duration, key: Option<&str>) -> (Arc<Door>, SocketAddr) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = listener.local_addr().unwrap();
        let door = Door::new(
            patience,
            key.map(str::to_string),
            Some(Key::new(&[1; 32], "talk")),
        );
        door.serve(listener);
        (door, at)
    }

    /// Another PC's supervisor, which answers askers of its node 0 (the files' questions are `copy`'s), offering its own PC's key to it.
    fn other_pc(
        secret: u8,
        here: talk::Here,
        local_key: Option<&str>,
    ) -> (SocketAddr, Arc<Mutex<talk::Here>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = listener.local_addr().unwrap();
        let shared = Arc::new(Mutex::new(here));
        let giver = Arc::new(talk::Giver {
            key: Key::new(&[secret; 32], "talk"),
            here: shared.clone(),
            local_key: local_key.map(str::to_string),
        });
        std::thread::spawn(move || {
            for mut peer in listener.incoming().flatten() {
                let giver = giver.clone();
                std::thread::spawn(move || {
                    let mut magic = [0; 4];
                    if peer.read_exact(&mut magic).is_ok() && &magic == talk::MAGIC {
                        let _ = talk::answer(peer, &giver);
                    }
                });
            }
        });
        (at, shared)
    }

    fn ask(at: SocketAddr) -> (TcpStream, BufReader<TcpStream>) {
        let stream = TcpStream::connect(at).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        (stream.try_clone().unwrap(), BufReader::new(stream))
    }

    fn line(from: &mut BufReader<TcpStream>) -> String {
        let mut line = String::new();
        let _ = from.read_line(&mut line);
        line.trim().to_string()
    }

    #[test]
    fn requests_go_to_node_zero_and_a_request_waits_for_a_ring() {
        let (door, at) = door(Duration::from_secs(10));
        door.set(None, true, "starting", json!({"ring": "starting"}));
        let (mut out, mut from) = ask(at);
        writeln!(out, "{{\"supervisor\":\"status\"}}").unwrap();
        assert_eq!(line(&mut from), "{\"ring\":\"starting\"}");
        assert!(
            !door.busy(Duration::ZERO),
            "a status request asks nothing of the ring"
        );
        writeln!(out, "{{\"append\":[1]}}").unwrap();
        std::thread::sleep(Duration::from_millis(300));
        assert!(
            !door.busy(Duration::from_secs(60)),
            "a request that waits for a ring does not keep it from changing"
        );
        door.set(Some(pretend_node()), false, "", Value::Null);
        assert_eq!(line(&mut from), "{\"token\":7}");
        assert_eq!(line(&mut from), "{\"done\":true}");
        std::thread::sleep(Duration::from_millis(100));
        assert!(!door.busy(Duration::ZERO));
        assert!(
            door.busy(Duration::from_secs(60)),
            "lines went a moment ago"
        );
        writeln!(out, "{{\"append\":[\"slow\"]}}").unwrap();
        std::thread::sleep(Duration::from_millis(300));
        assert!(door.busy(Duration::ZERO), "a request is with the ring");
        // node 0 ends: the program is told, its connection ends, and the requests without an answer no longer count
        writeln!(out, "{{\"quit\":true}}").unwrap();
        assert!(line(&mut from).starts_with("{\"error\":\"the ring ended before"));
        assert_eq!(line(&mut from), "");
        std::thread::sleep(Duration::from_millis(300));
        assert!(!door.busy(Duration::ZERO));
    }

    #[test]
    fn a_ring_on_its_way_is_waited_for_longer() {
        let (door, at) = door(Duration::from_millis(100));
        door.set(None, true, "the ring is starting", Value::Null);
        let (mut out, mut from) = ask(at);
        writeln!(out, "{{\"append\":[1]}}").unwrap();
        std::thread::sleep(Duration::from_millis(900));
        door.set(Some(pretend_node()), false, "", Value::Null);
        assert_eq!(line(&mut from), "{\"token\":7}");
        // one that never comes is not waited for without end
        door.set(None, true, "the ring is starting", Value::Null);
        let (mut out, mut from) = ask(at);
        let began = Instant::now();
        writeln!(out, "{{\"append\":[1]}}").unwrap();
        assert!(line(&mut from).contains("there is no ring to ask"));
        assert!(began.elapsed() >= Duration::from_secs(2));
        // and when nothing is coming any more, the request is told soon after, with the reason as it is then
        let (mut out, mut from) = ask(at);
        writeln!(out, "{{\"append\":[1]}}").unwrap();
        std::thread::sleep(Duration::from_millis(600));
        let began = Instant::now();
        door.set(None, false, "the copy broke off", Value::Null);
        assert_eq!(
            line(&mut from),
            "{\"error\":\"there is no ring to ask: the copy broke off\"}"
        );
        assert!(began.elapsed() < Duration::from_secs(1));
    }

    const KEY: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn with_the_pcs_key_a_program_must_offer_it_first_and_the_door_offers_it_to_the_node() {
        let (door, at) = keyed_door(Duration::from_millis(300), Some(KEY));
        door.set(
            Some(pretend_node_with(Some(KEY))),
            false,
            "",
            json!({"ring": "complete"}),
        );
        // a request, or the status, before the key: refused at once, nothing asked of the ring
        for first in ["{\"append\":[1]}", "{\"supervisor\":\"status\"}"] {
            let (mut out, mut from) = ask(at);
            writeln!(out, "{first}").unwrap();
            assert_eq!(
                line(&mut from),
                json!({"error": crate::ring_access::NEEDS_KEY}).to_string()
            );
            assert_eq!(line(&mut from), "", "and the connection ends");
        }
        // another key
        let (mut out, mut from) = ask(at);
        writeln!(out, "{{\"key\":\"{}\"}}", KEY.replace('0', "f")).unwrap();
        assert_eq!(
            line(&mut from),
            json!({"error": crate::ring_access::WRONG_KEY}).to_string()
        );
        assert!(
            !door.busy(Duration::from_secs(60)),
            "nothing of this reached the ring"
        );
        // the key, and then everything as without one; the login line is answered with nothing, and the pipelined request is
        let (mut out, mut from) = ask(at);
        writeln!(
            out,
            "{{\"key\": \"{KEY}\"}}
{{\"supervisor\":\"status\"}}"
        )
        .unwrap();
        assert_eq!(line(&mut from), "{\"ring\":\"complete\"}");
        writeln!(out, "{{\"append\":[1]}}").unwrap();
        assert_eq!(line(&mut from), "{\"token\":7}");
        assert_eq!(line(&mut from), "{\"done\":true}");
        // a node that wants a key the door does not have refuses what the door passes on
        let (door, at) = keyed_door(Duration::from_millis(300), Some(KEY));
        door.set(
            Some(pretend_node_with(Some(
                "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
            ))),
            false,
            "",
            Value::Null,
        );
        let (mut out, mut from) = ask(at);
        writeln!(
            out,
            "{{\"key\":\"{KEY}\"}}
{{\"append\":[1]}}"
        )
        .unwrap();
        assert_eq!(
            line(&mut from),
            json!({"error": crate::ring_access::WRONG_KEY}).to_string()
        );
    }

    #[test]
    fn a_refused_program_is_told_why_even_when_its_request_arrives_after_the_refusal() {
        let (door, at) = keyed_door(Duration::from_millis(300), Some(KEY));
        door.set(Some(pretend_node_with(Some(KEY))), false, "", Value::Null);
        for login in [
            format!("{{\"key\":\"{}\"}}", KEY.replace('0', "f")),
            "{\"append\":[1]}".to_string(),
        ] {
            let (mut out, mut from) = ask(at);
            writeln!(out, "{login}").unwrap();
            // the program's next line comes when the refusal is already written: a connection closed over it would be reset, and a reset can take the words with it
            std::thread::sleep(Duration::from_millis(60));
            let _ = writeln!(out, "{{\"append\":[2]}}");
            std::thread::sleep(Duration::from_millis(200));
            let wrong = login.contains("key");
            let said = if wrong {
                crate::ring_access::WRONG_KEY
            } else {
                crate::ring_access::NEEDS_KEY
            };
            assert_eq!(line(&mut from), json!({"error": said}).to_string());
        }
        assert!(
            !door.busy(Duration::from_secs(60)),
            "nothing of this reached the ring"
        );
    }

    #[test]
    fn a_door_without_a_key_leaves_a_login_out_and_does_not_pass_it_on() {
        let (door, at) = door(Duration::from_millis(300));
        door.set(Some(pretend_node()), false, "", Value::Null);
        let (mut out, mut from) = ask(at);
        writeln!(
            out,
            "{{\"key\":\"{KEY}\"}}
{{\"append\":[1]}}"
        )
        .unwrap();
        assert_eq!(
            line(&mut from),
            "{\"token\":7}",
            "one answer: the login was not a request"
        );
        assert_eq!(line(&mut from), "{\"done\":true}");
    }

    #[test]
    fn without_a_ring_a_request_is_told_so_and_a_web_page_s_line_is_refused() {
        let (door, at) = door(Duration::from_millis(300));
        door.set(None, false, "only one PC is there", Value::Null);
        let (mut out, mut from) = ask(at);
        writeln!(out, "{{\"append\":[1]}}").unwrap();
        assert_eq!(
            line(&mut from),
            "{\"error\":\"there is no ring to ask: only one PC is there\"}"
        );
        let (mut out, mut from) = ask(at);
        writeln!(out, "POST / HTTP/1.1").unwrap();
        assert!(line(&mut from).contains("one JSON object a line"));
        assert!(!door.busy(Duration::ZERO));
    }

    #[test]
    fn node_zero_on_another_pc_is_asked_through_its_supervisor_with_that_pc_s_key() {
        // this PC's key and the other PC's differ: the program offers this one's, and the other supervisor offers its own to its node 0
        let other_key = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        let node = pretend_node_at(Some(other_key));
        let (supervisor, here) = other_pc(
            1,
            talk::Here {
                epoch: 5,
                node: Some(node),
            },
            Some(other_key),
        );
        let (door, at) = keyed_door(Duration::from_secs(10), Some(KEY));
        door.set(
            Some(Node::Far {
                at: supervisor,
                epoch: 5,
            }),
            false,
            "",
            Value::Null,
        );
        let (mut out, mut from) = ask(at);
        writeln!(out, "{{\"key\":\"{KEY}\"}}\n{{\"append\":[1]}}").unwrap();
        assert_eq!(line(&mut from), "{\"token\":7}");
        assert_eq!(line(&mut from), "{\"done\":true}");
        writeln!(out, "{{\"append\":[2]}}").unwrap();
        assert_eq!(line(&mut from), "{\"token\":7}");
        assert_eq!(line(&mut from), "{\"done\":true}");
        // node 0 there ends with a request unanswered: told so, as for one of this PC
        writeln!(out, "{{\"append\":[\"slow\"]}}").unwrap();
        std::thread::sleep(Duration::from_millis(300));
        assert!(door.busy(Duration::ZERO));
        writeln!(out, "{{\"quit\":true}}").unwrap();
        assert!(line(&mut from).starts_with("{\"error\":\"the ring ended before"));
        // that PC no longer has node 0 of ring 5 (a ring formed again): the request waits for the next one, and is told when none comes
        *here.lock().unwrap() = talk::Here {
            epoch: 6,
            node: Some(node),
        };
        let (door, at) = keyed_door(Duration::from_millis(500), None);
        door.set(
            Some(Node::Far {
                at: supervisor,
                epoch: 5,
            }),
            false,
            "node 0 of the ring is on pc-2",
            Value::Null,
        );
        let (mut out, mut from) = ask(at);
        writeln!(out, "{{\"append\":[1]}}").unwrap();
        assert_eq!(
            line(&mut from),
            "{\"error\":\"there is no ring to ask: node 0 of the ring is on pc-2\"}"
        );
        // the ring's number told: it is asked
        door.set(
            Some(Node::Far {
                at: supervisor,
                epoch: 6,
            }),
            false,
            "",
            Value::Null,
        );
        let (mut out, mut from) = ask(at);
        writeln!(out, "{{\"append\":[1]}}").unwrap();
        assert_eq!(line(&mut from), "{\"token\":7}");
        // a PC of another ring (another secret) is not asked
        let (stranger, _) = other_pc(
            2,
            talk::Here {
                epoch: 6,
                node: Some(node),
            },
            Some(other_key),
        );
        door.set(
            Some(Node::Far {
                at: stranger,
                epoch: 6,
            }),
            false,
            "no answer",
            Value::Null,
        );
        let (mut out, mut from) = ask(at);
        writeln!(out, "{{\"append\":[1]}}").unwrap();
        assert!(line(&mut from).contains("there is no ring to ask"));
    }

    #[test]
    fn join_and_leave_are_answered_by_the_supervisor_and_reach_no_ring() {
        let (door, at) = keyed_door(Duration::from_millis(300), Some(KEY));
        door.set(
            Some(pretend_node_with(Some(KEY))),
            false,
            "",
            json!({"ring": "complete"}),
        );
        // before the supervisor says what it does with them: refused
        let (mut out, mut from) = ask(at);
        writeln!(out, "{{\"key\":\"{KEY}\"}}\n{{\"supervisor\":\"join\"}}").unwrap();
        assert!(line(&mut from).contains("takes no \\\"join\\\""));
        let asked = Arc::new(Mutex::new(Vec::new()));
        let seen = asked.clone();
        door.on_supervisor(Arc::new(move |word| {
            seen.lock().unwrap().push(word.to_string());
            json!({"supervisor": word, "guest": word == "leave"})
        }));
        let answer =
            |from: &mut BufReader<TcpStream>| serde_json::from_str::<Value>(&line(from)).unwrap();
        writeln!(out, "{{\"supervisor\":\"leave\"}}").unwrap();
        assert_eq!(
            answer(&mut from),
            json!({"supervisor": "leave", "guest": true})
        );
        writeln!(out, "{{\"supervisor\":\"join\"}}").unwrap();
        assert_eq!(
            answer(&mut from),
            json!({"supervisor": "join", "guest": false})
        );
        assert_eq!(*asked.lock().unwrap(), ["leave", "join"]);
        assert!(
            !door.busy(Duration::from_secs(60)),
            "nothing of this reached the ring"
        );
        // without the PC's key: refused before anything
        let (mut out, mut from) = ask(at);
        writeln!(out, "{{\"supervisor\":\"join\"}}").unwrap();
        assert_eq!(
            line(&mut from),
            json!({"error": crate::ring_access::NEEDS_KEY}).to_string()
        );
        assert_eq!(asked.lock().unwrap().len(), 2);
    }
}
