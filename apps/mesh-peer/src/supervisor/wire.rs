//! What the supervisors tell each other: a datagram a second from each to the others, sealed with the ring's secret. It holds no text and no weights: who the PC is, which files it holds, what its node does, the
//! ring in force and who should hold which files.
use super::files::Model;
use super::plan::Id;
use crate::node_status::NodeStats;
use std::net::{IpAddr, SocketAddr};

const MAGIC: &[u8; 4] = b"MSU4";
const TAG: usize = 32;
/// The longest datagram read.
pub const LONGEST: usize = 60_000;
/// How far the clock of a PC heard for the first time (since its start) may be from this one's: an old datagram sent again is not taken for a PC that is there.
pub const CLOCKS_APART_S: u64 = 120;

/// The key of the supervisors' messages, made from the ring's secret for this use only.
#[derive(Clone)]
pub struct Key(ring::hmac::Key);

impl Key {
    pub fn new(secret: &[u8; 32], use_of: &str) -> Self {
        let root = ring::hmac::Key::new(ring::hmac::HMAC_SHA256, secret);
        let derived = ring::hmac::sign(
            &root,
            format!("mesh-peer/supervisor/{use_of}/v1").as_bytes(),
        );
        Key(ring::hmac::Key::new(
            ring::hmac::HMAC_SHA256,
            derived.as_ref(),
        ))
    }

    pub fn raw(&self) -> &ring::hmac::Key {
        &self.0
    }
}

/// What a PC's node of the ring is doing, for the plan of number `epoch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    /// No node: no ring, or this PC has no place in it.
    #[default]
    Idle,
    /// The node reads its share.
    Loading,
    /// The share is read; the node waits for the others.
    Joining,
    /// The ring is complete.
    Ready,
    /// The node has ended.
    Ended,
    /// The node ended before its share was read: this PC cannot take the place.
    CannotLoad,
}

const PHASES: [(Phase, &str); 6] = [
    (Phase::Idle, "idle"),
    (Phase::Loading, "loading"),
    (Phase::Joining, "joining"),
    (Phase::Ready, "ready"),
    (Phase::Ended, "ended"),
    (Phase::CannotLoad, "cannot load"),
];

impl Phase {
    pub fn word(self) -> &'static str {
        PHASES
            .iter()
            .find(|(p, _)| *p == self)
            .expect("every phase has its word")
            .1
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NodeState {
    pub epoch: u64,
    pub phase: Phase,
    /// Why it ended: the node's last line.
    pub why: String,
    /// What the node said of itself last (`node_status`): none before its first status line, and none once it has ended.
    pub stats: Option<NodeStats>,
}

/// The ring in force: the PC of every place, in order. No members: no ring. A plan replaces every plan of a smaller number.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub epoch: u64,
    pub members: Vec<Id>,
    pub base_port: u16,
}

impl Plan {
    /// Whether this plan replaces `other`: a later number, or, of two made at once, the same one every PC picks.
    pub fn replaces(&self, other: &Plan) -> bool {
        (self.epoch, &self.members) > (other.epoch, &other.members)
    }

    pub fn place_of(&self, id: Id) -> Option<usize> {
        self.members.iter().position(|&m| m == id)
    }
}

/// A PC as another knows it, passed on so that a PC that is off is not forgotten by those that join later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Known {
    pub id: Id,
    pub held: u16,
    pub wanted: u16,
    pub front: bool,
    /// It only asks (`--guest`): it holds no files and has no place in a ring.
    pub guest: bool,
    /// Seconds since it was last heard.
    pub unheard_s: u64,
}

/// The file a PC is copying: which, and how much of how much has arrived.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copying {
    pub file: u8,
    pub done: u64,
    pub of: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Beat {
    pub id: Id,
    /// A number new at every start of the supervisor, and the datagram's number since.
    pub start: u64,
    pub seq: u64,
    /// The PC's clock, seconds since 1970.
    pub time: u64,
    pub name: String,
    /// Where it gives files out (TCP).
    pub copy_port: u16,
    pub held: u16,
    pub model: Option<Model>,
    pub front: bool,
    /// This PC only asks (`--guest`): it says it holds nothing, takes no place in a ring and copies nothing.
    pub guest: bool,
    /// The block of conversation numbers this PC's programs ask the ring with (`talk_block`): from `talk * CONVERSATIONS_A_PC`, so that the programs of two PCs never take the same number of node 0. 0: none chosen.
    pub talk: u32,
    /// People are asking the ring from this PC now.
    pub busy: bool,
    /// The copy under way here, if any.
    pub copying: Option<Copying>,
    /// `wanted` is what makes a ring soonest where none can be formed: copies it does not ask for are broken off.
    pub urgent: bool,
    pub node: NodeState,
    pub plan: Plan,
    /// Who should hold which files, as this PC last heard it from the one that decides (or decides itself).
    pub wanted: Vec<(Id, u16)>,
    pub known: Vec<Known>,
    /// Other supervisors' addresses, so that one address given at the start is enough.
    pub addresses: Vec<SocketAddr>,
}

/// The longest name and the longest reason sent, in bytes.
const NAME: usize = 64;
const WHY: usize = 200;

/// A string behind its length, cut at a whole character to `most` bytes.
fn put_text(out: &mut Vec<u8>, text: &str, most: usize) {
    let mut end = text.len().min(most);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    out.push(end as u8);
    out.extend_from_slice(&text.as_bytes()[..end]);
}

/// A list behind its length, cut to 255 entries.
fn put_list<T>(out: &mut Vec<u8>, list: &[T], mut each: impl FnMut(&mut Vec<u8>, &T)) {
    let n = list.len().min(255);
    out.push(n as u8);
    for entry in &list[..n] {
        each(out, entry);
    }
}

/// The datagram of a beat: packed by hand, so that with sixteen PCs it stays inside one frame of an ordinary network (about 800 bytes).
pub fn seal(key: &Key, b: &Beat) -> Vec<u8> {
    let mut body = Vec::with_capacity(1024);
    for n in [b.id, b.start, b.seq, b.time] {
        body.extend_from_slice(&n.to_le_bytes());
    }
    body.extend_from_slice(&b.copy_port.to_le_bytes());
    body.extend_from_slice(&b.held.to_le_bytes());
    body.push(
        u8::from(b.front)
            | u8::from(b.busy) << 1
            | u8::from(b.model.is_some()) << 2
            | u8::from(b.copying.is_some()) << 3
            | u8::from(b.urgent) << 4
            | u8::from(b.guest) << 5,
    );
    body.extend_from_slice(&b.talk.to_le_bytes());
    if let Some(model) = b.model {
        body.extend_from_slice(&model.to_le_bytes());
    }
    if let Some(c) = b.copying {
        body.push(c.file);
        body.extend_from_slice(&c.done.to_le_bytes());
        body.extend_from_slice(&c.of.to_le_bytes());
    }
    put_text(&mut body, &b.name, NAME);
    body.extend_from_slice(&b.node.epoch.to_le_bytes());
    body.push(
        PHASES
            .iter()
            .position(|(p, _)| *p == b.node.phase)
            .expect("every phase is listed") as u8,
    );
    put_text(&mut body, &b.node.why, WHY);
    body.push(u8::from(b.node.stats.is_some()));
    if let Some(s) = b.node.stats {
        body.extend_from_slice(&s.memory_mb.to_le_bytes());
        for n in [s.sent, s.resent, s.drafts, s.taken] {
            body.extend_from_slice(&n.to_le_bytes());
        }
    }
    body.extend_from_slice(&b.plan.epoch.to_le_bytes());
    body.extend_from_slice(&b.plan.base_port.to_le_bytes());
    put_list(&mut body, &b.plan.members, |out, m| {
        out.extend_from_slice(&m.to_le_bytes())
    });
    put_list(&mut body, &b.wanted, |out, (id, files)| {
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&files.to_le_bytes());
    });
    put_list(&mut body, &b.known, |out, k| {
        out.extend_from_slice(&k.id.to_le_bytes());
        out.extend_from_slice(&k.held.to_le_bytes());
        out.extend_from_slice(&k.wanted.to_le_bytes());
        out.push(u8::from(k.front) | u8::from(k.guest) << 1);
        out.extend_from_slice(&u32::try_from(k.unheard_s).unwrap_or(u32::MAX).to_le_bytes());
    });
    put_list(&mut body, &b.addresses, |out, a| {
        match a.ip() {
            IpAddr::V4(ip) => {
                out.push(4);
                out.extend_from_slice(&ip.octets());
            }
            IpAddr::V6(ip) => {
                out.push(6);
                out.extend_from_slice(&ip.octets());
            }
        }
        out.extend_from_slice(&a.port().to_le_bytes());
    });
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(ring::hmac::sign(key.raw(), &body).as_ref());
    out.extend(body);
    out
}

/// What is left of a datagram being read.
struct Left<'a>(&'a [u8]);

impl<'a> Left<'a> {
    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let (first, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(first)
    }

    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.bytes(N)?.try_into().ok()
    }

    fn u8(&mut self) -> Option<u8> {
        Some(self.array::<1>()?[0])
    }

    fn u16(&mut self) -> Option<u16> {
        self.array().map(u16::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.array().map(u64::from_le_bytes)
    }

    fn text(&mut self) -> Option<String> {
        let n = self.u8()?;
        String::from_utf8(self.bytes(usize::from(n))?.to_vec()).ok()
    }

    fn list<T>(&mut self, mut each: impl FnMut(&mut Left<'a>) -> Option<T>) -> Option<Vec<T>> {
        (0..self.u8()?).map(|_| each(self)).collect()
    }
}

fn read(body: &[u8]) -> Option<Beat> {
    let mut left = Left(body);
    let (id, start, seq, time) = (left.u64()?, left.u64()?, left.u64()?, left.u64()?);
    let (copy_port, held, flags) = (left.u16()?, left.u16()?, left.u8()?);
    let talk = u32::from_le_bytes(left.array()?);
    let model = if flags & 4 != 0 {
        Some(left.u64()?)
    } else {
        None
    };
    let copying = if flags & 8 != 0 {
        Some(Copying {
            file: left.u8()?,
            done: left.u64()?,
            of: left.u64()?,
        })
    } else {
        None
    };
    let name = left.text()?;
    let (node_epoch, phase, why) = (
        left.u64()?,
        PHASES.get(usize::from(left.u8()?))?.0,
        left.text()?,
    );
    let stats = match left.u8()? {
        0 => None,
        1 => Some(NodeStats {
            memory_mb: u32::from_le_bytes(left.array()?),
            sent: left.u64()?,
            resent: left.u64()?,
            drafts: left.u64()?,
            taken: left.u64()?,
        }),
        _ => return None,
    };
    let node = NodeState {
        epoch: node_epoch,
        phase,
        why,
        stats,
    };
    let (epoch, base_port) = (left.u64()?, left.u16()?);
    let plan = Plan {
        epoch,
        base_port,
        members: left.list(Left::u64)?,
    };
    let wanted = left.list(|l| Some((l.u64()?, l.u16()?)))?;
    let known = left.list(|l| {
        let (id, held, wanted, flags) = (l.u64()?, l.u16()?, l.u16()?, l.u8()?);
        Some(Known {
            id,
            held,
            wanted,
            front: flags & 1 != 0,
            guest: flags & 2 != 0,
            unheard_s: u64::from(u32::from_le_bytes(l.array()?)),
        })
    })?;
    let addresses = left.list(|l| {
        let ip = match l.u8()? {
            4 => IpAddr::from(l.array::<4>()?),
            6 => IpAddr::from(l.array::<16>()?),
            _ => return None,
        };
        Some(SocketAddr::new(ip, l.u16()?))
    })?;
    left.0.is_empty().then_some(Beat {
        id,
        start,
        seq,
        time,
        name,
        copy_port,
        held,
        model,
        front: flags & 1 != 0,
        guest: flags & 32 != 0,
        talk,
        busy: flags & 2 != 0,
        copying,
        urgent: flags & 16 != 0,
        node,
        plan,
        wanted,
        known,
        addresses,
    })
}

/// The beat in a datagram sealed with the same key, or nothing.
pub fn open(key: &Key, datagram: &[u8]) -> Option<Beat> {
    let rest = datagram.strip_prefix(MAGIC)?;
    if rest.len() < TAG {
        return None;
    }
    let (tag, body) = rest.split_at(TAG);
    ring::hmac::verify(key.raw(), body, tag).ok()?;
    read(body)
}

/// What of a PC's earlier datagrams keeps one sent again from counting.
#[derive(Clone, Copy, Debug)]
pub struct Last {
    pub start: u64,
    pub seq: u64,
}

/// Whether a beat is newer than what is known of its PC (`last`), at this PC's clock `now`.
pub fn fresh(beat: &Beat, last: Option<Last>, now: u64) -> bool {
    match last {
        Some(last) if last.start == beat.start => beat.seq > last.seq,
        _ => beat.time.abs_diff(now) <= CLOCKS_APART_S,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn beat() -> Beat {
        Beat {
            id: 7,
            start: u64::MAX - 3,
            seq: 12,
            time: 1_800_000_000,
            name: "pc-1".into(),
            copy_port: 47501,
            held: 0x000c,
            model: Some(0xfeed),
            front: true,
            guest: true,
            talk: 131_071,
            busy: false,
            copying: Some(Copying {
                file: 3,
                done: 1 << 20,
                of: 5 << 30,
            }),
            urgent: true,
            node: NodeState {
                epoch: 4,
                phase: Phase::Ended,
                why: "a link of the ring failed".into(),
                stats: Some(NodeStats {
                    memory_mb: 1709,
                    sent: u64::MAX - 1,
                    resent: 12,
                    drafts: 980,
                    taken: 700,
                }),
            },
            plan: Plan {
                epoch: 4,
                members: vec![7, 9],
                base_port: 47000,
            },
            wanted: vec![(7, 0x000c), (9, 0xff00)],
            known: vec![Known {
                id: 9,
                held: 1,
                wanted: 2,
                front: false,
                guest: true,
                unheard_s: 30,
            }],
            addresses: vec!["192.0.2.7:47500".parse().unwrap()],
        }
    }

    #[test]
    fn a_beat_opens_with_the_ring_s_secret_only() {
        let key = Key::new(&[1; 32], "beats");
        let sealed = seal(&key, &beat());
        assert_eq!(open(&key, &sealed), Some(beat()));
        assert_eq!(open(&Key::new(&[2; 32], "beats"), &sealed), None);
        assert_eq!(open(&Key::new(&[1; 32], "copies"), &sealed), None);
        let mut changed = sealed.clone();
        *changed.last_mut().unwrap() ^= 1;
        assert_eq!(open(&key, &changed), None);
        for cut in [0, 3, 4, 20, sealed.len() - 1] {
            assert_eq!(open(&key, &sealed[..cut]), None, "{cut}");
        }
    }

    #[test]
    fn with_sixteen_pcs_a_beat_fits_one_frame_of_a_network() {
        let key = Key::new(&[1; 32], "beats");
        let ids: Vec<u64> = (0..16).map(|i| u64::MAX - i).collect();
        let mut full = beat();
        full.name = "a name of thirty characters ...".into();
        full.node.why = String::new();
        full.node.stats = Some(NodeStats {
            memory_mb: u32::MAX,
            sent: u64::MAX,
            resent: u64::MAX,
            drafts: u64::MAX,
            taken: u64::MAX,
        });
        full.plan.members = ids.clone();
        full.wanted = ids.iter().map(|&id| (id, 3)).collect();
        full.known = ids[1..]
            .iter()
            .map(|&id| Known {
                id,
                held: 3,
                wanted: 3,
                front: false,
                guest: false,
                unheard_s: u64::from(u32::MAX),
            })
            .collect();
        full.addresses = (0..15)
            .map(|i| SocketAddr::from(([192, 0, 2, i], 47500)))
            .collect();
        let sealed = seal(&key, &full);
        assert!(sealed.len() < 1200, "{}", sealed.len());
        println!(
            "a beat of sixteen PCs: {} bytes (the status of the node in it: 37 of them)",
            sealed.len()
        );
        assert_eq!(open(&key, &sealed), Some(full.clone()));
        // a long reason and a name of many bytes a character are cut at a whole character
        full.name = "\u{e8}".repeat(100);
        full.node.why = "x".repeat(1000);
        full.addresses = vec!["[2001:db8::7]:47500".parse().unwrap()];
        let read = open(&key, &seal(&key, &full)).expect("read");
        assert_eq!(
            (read.name.len(), read.node.why.len(), read.addresses),
            (64, 200, full.addresses)
        );
    }

    #[test]
    fn a_beat_sent_again_does_not_count() {
        let b = beat();
        assert!(fresh(&b, None, b.time + 60));
        assert!(
            !fresh(&b, None, b.time + CLOCKS_APART_S + 1),
            "an old one of a start never heard"
        );
        assert!(
            fresh(
                &b,
                Some(Last {
                    start: b.start,
                    seq: 11
                }),
                0
            ),
            "of a start heard, the numbers decide, whatever the clocks"
        );
        assert!(!fresh(
            &b,
            Some(Last {
                start: b.start,
                seq: 12
            }),
            b.time
        ));
        assert!(
            fresh(&b, Some(Last { start: 1, seq: 999 }), b.time),
            "started again"
        );
    }

    #[test]
    fn of_two_plans_every_pc_picks_the_same() {
        let older = Plan {
            epoch: 4,
            members: vec![1, 2],
            base_port: 0,
        };
        let newer = Plan {
            epoch: 5,
            members: Vec::new(),
            base_port: 0,
        };
        let rival = Plan {
            epoch: 5,
            members: vec![3, 4],
            base_port: 0,
        };
        assert!(newer.replaces(&older) && !older.replaces(&newer));
        assert!(rival.replaces(&newer) && !newer.replaces(&rival));
        assert!(!rival.replaces(&rival.clone()));
    }
}
