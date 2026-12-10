//! A reliable, authenticated datagram link for the exchange between owners (ADR 0101, PERF-188): the step of a butterfly all-reduce over UDP instead of TCP, with what UDP lacks added and nothing more.
//!
//! Why. On the loopback of an ordinary PC a step of the exchange costs 40 to 60 us over UDP datagrams and about 100 over TCP, and each further row 2 to 20 us a step against 40 to 100 (PERF-186). A datagram
//! is neither reliable nor secret nor authentic, so this adds: an authenticated encryption of every datagram (AES-128-GCM of `ring`), a sequence number and an acknowledgement in its header, and a retransmission after a
//! timeout. It is for a lock-step exchange (each side sends its message of the step and waits for the other's), not for a stream.
//!
//! The datagram: `kind (1) | seq (8, little endian) | ack (8)`, then the payload encrypted and a 16-byte tag. The header is authenticated (it is the associated data); the nonce is the kind and three zero bytes and then
//! the 64-bit number (the sequence number of a data message, the counter of an acknowledgement alone). The key of each direction is derived by HKDF-SHA256 from a shared secret and from what names this link in this
//! run, so a nonce is never used twice under a key (each counter only grows; a retransmission is the very same datagram) and a datagram sent by one side is not accepted by the same side. `kind` 0 is data, 1 is an acknowledgement
//! alone (no payload). `ack` is the number of messages of the peer that this side has delivered, in order: every datagram carries it, so the acknowledgements of a lock-step exchange ride on the messages of the next
//! step and cost nothing.
//!
//! Delivery. A message is delivered when its number is the next expected, once and in order. A datagram that is older (a retransmission whose acknowledgement was lost) is answered by an acknowledgement alone and not
//! delivered again; one from the future is dropped (the sender goes back and sends from its oldest unacknowledged message, as it does after every timeout, the timeout doubling up to a limit). A datagram whose tag does
//! not verify is dropped and counted. At most `WINDOW` messages are unacknowledged: `send` waits (retransmitting) for acknowledgements when the window is full.
//!
//! Time. A socket timeout on Windows lasts 15 to 17 ms whatever it is set to (the timer's granularity: PERF-188 measured 2 ms asked and 15.8 got), so the link never sleeps in the socket: its port is non-blocking
//! and every wait is a loop that polls the port and the timers (`service`), yielding the CPU when nothing came for a while. A node that talks to several peers must call `service` on its other links while it waits
//! on one (`recv_serving`), or a message lost on a link it is not waiting on is retransmitted only when it next waits there, and a butterfly that has lost the last message of a step stalls for good.
//!
//! Keys. The nodes of a ring share one secret, so every link of every run needs keys of its own: before a link is used its two ends greet each other (`greet`), each with a random value drawn for this run, in
//! greetings authenticated under the secret, and the keys come from the secret, both values, the two nodes and the size of the ring. Until 2026-12-05 the ring programs gave every link the same two keys, with
//! nonces counting from zero on each (PERF-188, PERF-347). A secret that leaks later still opens recorded traffic: there is no ephemeral key exchange.
use ring::{aead, hkdf, hmac};
use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Most bytes of a payload: one datagram, below the 65,507 of UDP over IPv4 less the header and the tag. Larger messages are sent as several.
pub const MAX_PAYLOAD: usize = 60_000;
const HEADER: usize = 17;
/// The most datagrams and bytes handed to the system in one call: eight keeps a burst small for the receiver and a switch (PERF-288: as fast per sum as 64 on the laptop); a UDP send is under 65,536 bytes.
const MOST_TOGETHER: usize = 8;
const MOST_BYTES_TOGETHER: usize = 65_000;
const TAG: usize = 16;
/// Messages that may be unacknowledged at once, unless the link is told otherwise (`UdpLink::set_window`).
const WINDOW: usize = 8;
/// The most messages a link may be told to keep unacknowledged.
pub const MAX_WINDOW: usize = 256;
/// The receive buffer a link asks for when its window is larger than `WINDOW` (Windows' own is 64 KB, which a window of 64 datagrams of an Ethernet overflows).
const RECEIVE_BUFFER_BYTES: usize = 4 << 20;
const DATA: u8 = 0;
const ACK: u8 = 1;
/// The timeout before a retransmission: the smoothed time an acknowledgement takes to come back plus four times its deviation (RFC 6298), between these bounds, doubling at every retransmission and falling back at every
/// acknowledgement. In a lock-step exchange the acknowledgement of a message rides on the peer's next one, so the time it takes includes the peer's computing between two steps: a fixed 1 ms would retransmit
/// every message of an owner that computes for 5 ms. Before the first measurement it is `RTO_FIRST`.
pub const RTO_MIN: Duration = Duration::from_micros(300);
const RTO_MAX: Duration = Duration::from_millis(250);
const RTO_FIRST: Duration = Duration::from_millis(20);
/// A link that hears nothing for this long gives up with `TimedOut`.
const GIVE_UP: Duration = Duration::from_secs(5);
/// A wait that has polled this long without a datagram starts to yield the CPU between polls.
const SPIN: Duration = Duration::from_micros(300);
/// A wait that has had nothing for this long sleeps a millisecond between polls: no step of an exchange takes this long, so it is a node waiting for the other nodes to be asked something (a conversation), and it
/// must not hold a core meanwhile. It costs up to a millisecond (15 on Windows, its timer's grain) when the wait ends.
const IDLE: Duration = Duration::from_millis(50);
/// How often a wait services the caller's other links (far below the timeouts, which are 1 ms and more).
const OTHERS_EVERY: Duration = Duration::from_micros(100);

/// The two sides of a link: the keys of the two directions are swapped between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Initiator,
    Responder,
}

/// The length of a derived key, for HKDF.
struct KeyBytes(usize);

impl hkdf::KeyType for KeyBytes {
    fn len(&self) -> usize {
        self.0
    }
}

/// The keys of a link: one to seal what this side sends, one to open what it receives.
pub struct SessionKeys {
    send: aead::LessSafeKey,
    recv: aead::LessSafeKey,
}

/// What the secret and every derivation from it start with.
const SALT: &[u8] = b"mesh udp link v2";

fn extract(secret: &[u8]) -> io::Result<hkdf::Prk> {
    if secret.len() < 16 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the secret of a datagram link must be at least 16 bytes",
        ));
    }
    Ok(hkdf::Salt::new(hkdf::HKDF_SHA256, SALT).extract(secret))
}

impl SessionKeys {
    /// Derives the two directional keys from a shared `secret` (at least 16 bytes of key material that both sides hold and nobody else does) and `session`, which MUST differ between every two links and every two
    /// runs that share the secret: the nonces of a link count from zero, so the same keys twice repeat them. A ring's links get theirs from `greet`.
    pub fn for_session(secret: &[u8], session: &[u8], role: Role) -> io::Result<Self> {
        let prk = extract(secret)?;
        let derive = |label: &[u8]| -> io::Result<aead::LessSafeKey> {
            let mut key = [0_u8; 16];
            prk.expand(&[label, session], KeyBytes(16))
                .and_then(|okm| okm.fill(&mut key))
                .map_err(|_| io::Error::other("key derivation failed"))?;
            let unbound = aead::UnboundKey::new(&aead::AES_128_GCM, &key)
                .map_err(|_| io::Error::other("key setup failed"))?;
            Ok(aead::LessSafeKey::new(unbound))
        };
        let (to_responder, to_initiator) = (
            derive(b"initiator to responder")?,
            derive(b"responder to initiator")?,
        );
        Ok(match role {
            Role::Initiator => Self {
                send: to_responder,
                recv: to_initiator,
            },
            Role::Responder => Self {
                send: to_initiator,
                recv: to_responder,
            },
        })
    }
}

/// A greeting between the two ends of a link before they have keys: `magic (4) | waiting (1) | from (2) | to (2) | nodes (2) | the sender's value (16) | the receiver's value as the sender knows it (16) | tag (32)`,
/// the tag an HMAC-SHA256 of everything before it under a key derived from the secret. A datagram of a link begins with its kind (0 or 1), never with the magic.
const GREETING: usize = 4 + 1 + 2 + 2 + 2 + 16 + 16 + 32;
const GREETING_MAGIC: &[u8; 4] = b"MQL2";
/// Where the tag of a greeting begins.
const SIGNED: usize = GREETING - 32;
/// How often a node that has not been answered greets again.
const GREET_EVERY: Duration = Duration::from_millis(100);

/// Which link this is: this node, the partner and the size of their ring. The other end says the same of it, mirrored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkPlace {
    pub me: u16,
    pub partner: u16,
    pub nodes: u16,
}

/// What a greeted link needs besides its port: keys of its own, and what answers a partner that did not get this end's last greeting.
pub struct Greeted {
    keys: SessionKeys,
    answer: Answer,
}

struct Answer {
    key: hmac::Key,
    place: LinkPlace,
    /// The partner's value of this run.
    partners: [u8; 16],
    /// This end's last greeting: it holds the partner's value and waits for nothing.
    ready: [u8; GREETING],
}

/// A greeting of the partner, read and verified.
struct Heard {
    waiting: bool,
    sender: [u8; 16],
    seen: [u8; 16],
}

fn greeting_key(secret: &[u8]) -> io::Result<hmac::Key> {
    let mut key = [0_u8; 32];
    extract(secret)?
        .expand(&[b"greeting"], KeyBytes(32))
        .and_then(|okm| okm.fill(&mut key))
        .map_err(|_| io::Error::other("key derivation failed"))?;
    Ok(hmac::Key::new(hmac::HMAC_SHA256, &key))
}

fn greeting(
    key: &hmac::Key,
    place: LinkPlace,
    waiting: bool,
    mine: &[u8; 16],
    theirs: Option<&[u8; 16]>,
) -> [u8; GREETING] {
    let mut g = [0_u8; GREETING];
    g[..4].copy_from_slice(GREETING_MAGIC);
    g[4] = u8::from(waiting);
    g[5..7].copy_from_slice(&place.me.to_le_bytes());
    g[7..9].copy_from_slice(&place.partner.to_le_bytes());
    g[9..11].copy_from_slice(&place.nodes.to_le_bytes());
    g[11..27].copy_from_slice(mine);
    if let Some(theirs) = theirs {
        g[27..SIGNED].copy_from_slice(theirs);
    }
    let tag = hmac::sign(key, &g[..SIGNED]);
    g[SIGNED..].copy_from_slice(tag.as_ref());
    g
}

/// The datagram as a greeting of the partner of `place` to this node, if its tag verifies.
fn read_greeting(key: &hmac::Key, place: LinkPlace, datagram: &[u8]) -> Option<Heard> {
    if datagram.len() != GREETING || !datagram.starts_with(GREETING_MAGIC) {
        return None;
    }
    hmac::verify(key, &datagram[..SIGNED], &datagram[SIGNED..]).ok()?;
    let number = |at: usize| u16::from_le_bytes([datagram[at], datagram[at + 1]]);
    if (number(5), number(7), number(9)) != (place.partner, place.me, place.nodes) {
        return None;
    }
    Some(Heard {
        waiting: datagram[4] == 1,
        sender: datagram[11..27].try_into().ok()?,
        seen: datagram[27..SIGNED].try_into().ok()?,
    })
}

/// Greets the partners of this node's links, all at once, and gives each link keys of its own: each end draws a random value and learns the other's in greetings authenticated under the secret, and is done when it
/// receives a greeting that says its own value back, which only a partner that holds the secret and heard it in this run can send. A greeting recorded from another run therefore opens nothing. Waits up to
/// `patience` for partners that have not started yet. The ports come back in their order, with what each link needs (`UdpLink::greeted`).
pub fn greet<P: DatagramPort>(
    links: &mut [(LinkPlace, P)],
    secret: &[u8],
    patience: Duration,
) -> io::Result<Vec<Greeted>> {
    struct Side {
        mine: [u8; 16],
        theirs: Option<[u8; 16]>,
        done: bool,
        sent: Option<Instant>,
        /// Something that looked like a greeting and did not verify came from the partner's address.
        stranger: bool,
    }
    let key = greeting_key(secret)?;
    let mut sides = Vec::with_capacity(links.len());
    for _ in links.iter() {
        let mut mine = [0_u8; 16];
        getrandom::fill(&mut mine)
            .map_err(|e| io::Error::other(format!("the system gave no random bytes: {e}")))?;
        sides.push(Side {
            mine,
            theirs: None,
            done: false,
            sent: None,
            stranger: false,
        });
    }
    let mut buf = vec![0_u8; HEADER + MAX_PAYLOAD + TAG];
    let started = Instant::now();
    while sides.iter().any(|s| !s.done) {
        let mut quiet = true;
        for ((place, port), s) in links.iter_mut().zip(&mut sides) {
            if !s.done && s.sent.is_none_or(|t| t.elapsed() >= GREET_EVERY) {
                port.send(&greeting(&key, *place, true, &s.mine, s.theirs.as_ref()))?;
                s.sent = Some(Instant::now());
            }
            for _ in 0..16 {
                let Some(len) = port.try_recv(&mut buf)? else {
                    break;
                };
                quiet = false;
                // anything else, data of a partner that is done already among it, is dropped: it will be sent again
                let Some(heard) = read_greeting(&key, *place, &buf[..len]) else {
                    s.stranger |= buf[..len].starts_with(GREETING_MAGIC);
                    continue;
                };
                if s.done && !heard.waiting {
                    continue;
                }
                if s.done && s.theirs == Some(heard.sender) {
                    port.send(&greeting(&key, *place, false, &s.mine, s.theirs.as_ref()))?;
                } else if !s.done && heard.seen == s.mine {
                    (s.theirs, s.done) = (Some(heard.sender), true);
                    port.send(&greeting(&key, *place, false, &s.mine, s.theirs.as_ref()))?;
                } else if s.theirs != Some(heard.sender) {
                    // a value not known yet (the partner started, or started again): it is told that it was heard
                    (s.theirs, s.done) = (Some(heard.sender), false);
                    port.send(&greeting(&key, *place, true, &s.mine, s.theirs.as_ref()))?;
                    s.sent = Some(Instant::now());
                }
            }
        }
        if started.elapsed() > patience && sides.iter().any(|s| !s.done) {
            let missing: Vec<String> = links
                .iter()
                .zip(&sides)
                .filter(|(_, s)| !s.done)
                .map(|((place, _), s)| {
                    format!(
                        "node {}{}",
                        place.partner,
                        if s.stranger {
                            " (it greets, but not with this secret, ring size or version)"
                        } else {
                            ""
                        }
                    )
                })
                .collect();
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("no answer to the greeting from {}", missing.join(", ")),
            ));
        }
        if quiet {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    links
        .iter()
        .zip(sides)
        .map(|((place, _), s)| {
            let theirs = s
                .theirs
                .ok_or_else(|| io::Error::other("a link greeted without the partner's value"))?;
            let (role, first, second) = if place.me < place.partner {
                (Role::Initiator, &s.mine, &theirs)
            } else {
                (Role::Responder, &theirs, &s.mine)
            };
            let mut session = Vec::with_capacity(6 + 32);
            for number in [
                place.nodes,
                place.me.min(place.partner),
                place.me.max(place.partner),
            ] {
                session.extend_from_slice(&number.to_le_bytes());
            }
            session.extend_from_slice(first);
            session.extend_from_slice(second);
            Ok(Greeted {
                keys: SessionKeys::for_session(secret, &session, role)?,
                answer: Answer {
                    key: key.clone(),
                    place: *place,
                    partners: theirs,
                    ready: greeting(&key, *place, false, &s.mine, Some(&theirs)),
                },
            })
        })
        .collect()
}

/// The links of node `me` of a ring of `nodes` over its connected sockets, one a partner: greeted together (`greet`), each with keys of its own.
pub fn greet_sockets(
    me: usize,
    nodes: usize,
    sockets: Vec<(usize, std::net::UdpSocket)>,
    secret: &[u8],
    patience: Duration,
) -> io::Result<Vec<(usize, UdpLink<ConnectedUdp>)>> {
    let number = |n: usize| {
        u16::try_from(n).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "a ring has at most 65535 nodes",
            )
        })
    };
    let mut ports = Vec::with_capacity(sockets.len());
    for (partner, socket) in sockets {
        ports.push((
            LinkPlace {
                me: number(me)?,
                partner: number(partner)?,
                nodes: number(nodes)?,
            },
            ConnectedUdp::new(socket)?,
        ));
    }
    let greeted = greet(&mut ports, secret, patience)?;
    Ok(ports
        .into_iter()
        .zip(greeted)
        .map(|((place, port), greeted)| {
            (usize::from(place.partner), UdpLink::greeted(port, greeted))
        })
        .collect())
}

/// What a link sends datagrams through: a connected UDP socket, or a test double that loses, duplicates and reorders them.
pub trait DatagramPort {
    fn send(&mut self, datagram: &[u8]) -> io::Result<()>;
    /// Several datagrams one after the other in `datagrams`, each of `segment` bytes but the last, which may be shorter: handed to the system in ONE call where it can cut them apart itself (`ConnectedUdp`; PERF-287,
    /// PERF-288: a call costs far more than a further datagram in it), else one call each. What arrives is the same datagrams.
    fn send_together(&mut self, datagrams: &[u8], segment: usize) -> io::Result<()> {
        datagrams
            .chunks(segment.max(1))
            .try_for_each(|datagram| self.send(datagram))
    }
    /// For measurements: `send_together` one call a datagram (`false`) or in one (`true`, the default); `false` back where the port has no such way.
    fn set_together(&mut self, _on: bool) -> bool {
        false
    }
    /// A datagram that has already arrived, copied into `buf`; `Ok(None)` when there is none. Never waits.
    fn try_recv(&mut self, buf: &mut [u8]) -> io::Result<Option<usize>>;
    /// Asks the system to poll the network card's receive queue itself when a read finds the socket empty, for up to `micros` microseconds (Linux `SO_BUSY_POLL`), instead of waiting for the card's interrupt and the
    /// softirq that follows; `false` where that is not possible (other systems, a double, a refused option). A datagram is never changed by it.
    fn set_busy_poll(&mut self, _micros: u32) -> bool {
        false
    }
    /// Puts a transmit limit on the port (`LinkLimit`: an emulated network card, for a test on a network faster than the one the ring is meant for) or, with `None`, takes it off; `false` where the port has none.
    fn set_limit(&mut self, _limit: Option<LinkLimit>) -> bool {
        false
    }
    /// Waits until every datagram the port holds back (a transmit limit) has been handed to the network; nothing to do without one.
    fn drain(&mut self) -> io::Result<()> {
        Ok(())
    }
    /// Asks the system for a receive buffer of `bytes` (it may give less: Linux caps it); `false` where there is none to ask for.
    fn set_receive_buffer(&mut self, _bytes: usize) -> bool {
        false
    }
    /// Hands to the network the held-back datagrams whose time has come, without waiting; nothing to do without a transmit limit.
    fn release_due(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Bytes an Ethernet frame costs on the wire beyond its IP packet: header 14, frame check 4, preamble 8, inter-frame gap 12.
const ETHERNET_OVERHEAD: usize = 38;
const IPV4_HEADER: usize = 20;
const UDP_HEADER: usize = 8;
/// The shortest frame on the wire: 64 bytes with its check, and the preamble and the gap.
const MIN_FRAME_ON_WIRE: usize = 84;

/// What a UDP datagram of `len` bytes of payload costs on an Ethernet of `mtu` bytes (IPv4, a datagram above the MTU goes in fragments): the bytes on the wire of all its frames, and of the last one.
pub fn wire_bytes(len: usize, mtu: usize) -> (usize, usize) {
    let ip_payload = len + UDP_HEADER;
    let room = (mtu - IPV4_HEADER) / 8 * 8; // a fragment carries a multiple of 8 bytes
    if ip_payload <= mtu - IPV4_HEADER {
        let frame = (ip_payload + IPV4_HEADER + ETHERNET_OVERHEAD).max(MIN_FRAME_ON_WIRE);
        return (frame, frame);
    }
    let before_last = (ip_payload - 1) / room;
    let last =
        (ip_payload - before_last * room + IPV4_HEADER + ETHERNET_OVERHEAD).max(MIN_FRAME_ON_WIRE);
    (
        before_last * (room + IPV4_HEADER + ETHERNET_OVERHEAD) + last,
        last,
    )
}

/// An emulated network card for a test of the ring on a slower network than the cluster's (a 1 Gbit/s office LAN on a cloud's 25): every datagram the node sends takes the time its frames need at `mbps` megabits a second,
/// one after the other (the card sends one frame at a time whatever link or partner they are for: one limit, shared by every link of the node, is cloned to all of them), and is handed to the real network when that time
/// is over, so the partner sees it no sooner than a card of that speed would have delivered it, plus the cluster's own latency. With `switch` the delivery also waits one more frame time, the store-and-forward of a switch
/// (it receives a frame whole before it sends it on; frames follow each other, so a message of several frames pays it once). NOT modelled: the latency and the jitter of real cards, switches and drivers, the receiving side
/// (a node receives from one partner at a time in the butterfly, so the sender's limit is the receiver's), and anything above the link layer.
#[derive(Clone, Debug)]
pub struct LinkLimit {
    mbps: u32,
    mtu: usize,
    switch: bool,
    next_free: Arc<Mutex<Option<Instant>>>,
    /// How long after the card (and the switch) a datagram arrives (`delayed`).
    delay: Duration,
}

fn wire_nanos(bytes: usize, mbps: u32) -> u64 {
    bytes as u64 * 8000 / u64::from(mbps)
}

impl LinkLimit {
    /// A card of `mbps` megabits a second (10 to 100,000) on an Ethernet of `mtu` bytes (576 to 9,000: 1,500 is the usual, 9,000 jumbo frames).
    pub fn new(mbps: u32, mtu: usize, switch: bool) -> io::Result<Self> {
        if !(10..=100_000).contains(&mbps) || !(576..=9000).contains(&mtu) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a link limit is 10 to 100,000 Mbit/s on an MTU of 576 to 9,000",
            ));
        }
        Ok(Self {
            mbps,
            mtu,
            switch,
            next_free: Arc::new(Mutex::new(None)),
            delay: Duration::ZERO,
        })
    }

    /// The same card with `delay` more from the card to the partner, as the latency of a network: it holds no later datagram back at the card.
    pub fn delayed(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    /// When a datagram of `len` bytes sent at `now` is handed to the network: the card sends it when it is free (after the datagrams before it, whichever link they went to) and is done `wire time` later.
    pub fn schedule(&self, now: Instant, len: usize) -> Instant {
        let (all, last) = wire_bytes(len, self.mtu);
        let mut free = self.next_free.lock().unwrap_or_else(|e| e.into_inner());
        let done =
            free.map_or(now, |f| f.max(now)) + Duration::from_nanos(wire_nanos(all, self.mbps));
        *free = Some(done);
        let done = done + self.delay;
        if self.switch {
            done + Duration::from_nanos(wire_nanos(last, self.mbps))
        } else {
            done
        }
    }
}

/// The datagrams a limited port holds back, each with the instant it goes out; in order, as a card's queue is.
struct Pacing {
    limit: LinkLimit,
    pending: VecDeque<(Instant, Vec<u8>, usize)>,
}

/// A non-blocking UDP socket connected to its peer.
pub struct ConnectedUdp {
    socket: std::net::UdpSocket,
    pacing: Option<Pacing>,
    /// The size the system is told to cut a send into (`cut_by_system`); 0: it cuts nothing.
    cut: usize,
    /// Whether several datagrams go in one call: unless turned off, and until the system refuses it.
    together: bool,
}

/// Tells the system to cut every send of this socket longer than `segment` bytes into datagrams of that size, the last one as long as what is left (0: no cutting). `false` where it cannot (Windows
/// `UDP_SEND_MSG_SIZE`, Linux `UDP_SEGMENT`; other systems have neither).
#[cfg(windows)]
fn cut_by_system(socket: &std::net::UdpSocket, segment: usize) -> bool {
    use std::os::windows::io::AsRawSocket;
    #[link(name = "ws2_32")]
    unsafe extern "system" {
        fn setsockopt(socket: usize, level: i32, name: i32, value: *const u8, len: i32) -> i32;
    }
    const IPPROTO_UDP: i32 = 17;
    const UDP_SEND_MSG_SIZE: i32 = 2;
    let value = segment as u32;
    // SAFETY: the socket is open for the call, the address and the length are of one `u32` that lives through it.
    unsafe {
        setsockopt(
            socket.as_raw_socket() as usize,
            IPPROTO_UDP,
            UDP_SEND_MSG_SIZE,
            std::ptr::from_ref(&value).cast(),
            4,
        ) == 0
    }
}

#[cfg(target_os = "linux")]
fn cut_by_system(socket: &std::net::UdpSocket, segment: usize) -> bool {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn setsockopt(
            fd: i32,
            level: i32,
            name: i32,
            value: *const core::ffi::c_void,
            len: u32,
        ) -> i32;
    }
    const SOL_UDP: i32 = 17;
    const UDP_SEGMENT: i32 = 103;
    let value = segment as i32;
    // SAFETY: a valid descriptor of this socket, the address and the length of one `i32` that lives through the call.
    unsafe {
        setsockopt(
            socket.as_raw_fd(),
            SOL_UDP,
            UDP_SEGMENT,
            std::ptr::from_ref(&value).cast(),
            4,
        ) == 0
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
fn cut_by_system(_: &std::net::UdpSocket, segment: usize) -> bool {
    segment == 0
}

/// Hands `datagrams` (each of `segment` bytes, the last maybe shorter; one if no longer than that) to the system: in one call it cuts, while `together` holds, else one call each. A send the system refuses to cut
/// (a card or a path that cannot) turns `together` off for good and goes one call each.
fn put(
    socket: &std::net::UdpSocket,
    cut: &mut usize,
    together: &mut bool,
    datagrams: &[u8],
    segment: usize,
) -> io::Result<()> {
    let several = datagrams.len() > segment;
    // what the socket must be told: this send's cutting, or none where the size in force would cut what is one datagram
    let wanted = if several && *together {
        segment
    } else if !several && (*cut == 0 || datagrams.len() <= *cut) {
        *cut
    } else {
        0
    };
    if wanted != *cut {
        if cut_by_system(socket, wanted) {
            *cut = wanted;
        } else {
            *together = false;
        }
    }
    if several && *cut == segment {
        if send_on(socket, datagrams).is_ok() {
            return Ok(());
        }
        *together = false;
        if cut_by_system(socket, 0) {
            *cut = 0;
        }
    }
    datagrams
        .chunks(segment.max(1))
        .try_for_each(|datagram| send_on(socket, datagram))
}

/// What a connected UDP socket reports after an ICMP "port unreachable" from the partner: Windows says the connection was reset, Linux that it was refused. Neither ends the link: the partner may not have started yet.
fn port_closed(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionRefused
    )
}

fn send_on(socket: &std::net::UdpSocket, datagram: &[u8]) -> io::Result<()> {
    loop {
        let started = profile::start();
        let sent = socket.send(datagram);
        profile::end(started, profile::SEND);
        match sent {
            Ok(_) => return Ok(()),
            // A full send buffer: poll again (a datagram link is not a stream).
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => std::hint::spin_loop(),
            // The peer's port was closed: the ICMP answer of a datagram that found nobody (a partner not started yet). The datagram is lost, which is what a retransmission is for.
            Err(e) if port_closed(&e) => return Ok(()),
            Err(e) => return Err(e),
        }
    }
}

/// The busy polling every link socket is given when it is made (PERF-219: on the cloud's nodes it cut the exchange by 14 to 16 percent at every number of rows, 50 and 200 microseconds the same): the kernel polls the card's
/// receive queue itself while a read finds the socket empty instead of waiting for the interrupt. The environment variable `MESH_BUSY_POLL` (microseconds, 0 for off) overrides it. Best effort: Linux only, and the option needs the
/// privilege to raise the limit (root, as the cloud's nodes run, or `net.core.busy_read` set), so an ordinary user's program on another system simply goes without.
pub const DEFAULT_BUSY_POLL_MICROS: u32 = 50;

/// The busy polling of a new link socket: `MESH_BUSY_POLL` if it holds a number of microseconds, else `DEFAULT_BUSY_POLL_MICROS`.
pub fn default_busy_poll_micros() -> u32 {
    std::env::var("MESH_BUSY_POLL")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&m| m <= 1000)
        .unwrap_or(DEFAULT_BUSY_POLL_MICROS)
}

impl ConnectedUdp {
    pub fn new(socket: std::net::UdpSocket) -> io::Result<Self> {
        socket.set_nonblocking(true)?;
        let mut port = Self {
            socket,
            pacing: None,
            cut: 0,
            together: true,
        };
        // best effort: a refused option (no privilege, another system) leaves the socket as it was
        let _ = port.set_busy_poll(default_busy_poll_micros());
        Ok(port)
    }

    /// Hands to the network every held-back datagram whose time has come (`LinkLimit`); nothing on a port with no limit.
    fn pump(&mut self) -> io::Result<()> {
        let Some(pacing) = self.pacing.as_mut() else {
            return Ok(());
        };
        if pacing.pending.is_empty() {
            return Ok(());
        }
        let now = Instant::now();
        while pacing.pending.front().is_some_and(|(at, ..)| *at <= now) {
            if let Some((_, datagrams, segment)) = pacing.pending.pop_front() {
                put(
                    &self.socket,
                    &mut self.cut,
                    &mut self.together,
                    &datagrams,
                    segment,
                )?;
            }
        }
        Ok(())
    }
}

impl DatagramPort for ConnectedUdp {
    #[cfg(target_os = "linux")]
    fn set_busy_poll(&mut self, micros: u32) -> bool {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn setsockopt(
                fd: i32,
                level: i32,
                name: i32,
                value: *const core::ffi::c_void,
                len: u32,
            ) -> i32;
        }
        const SOL_SOCKET: i32 = 1;
        const SO_BUSY_POLL: i32 = 46;
        let value = micros as i32;
        // SAFETY: a valid descriptor of this socket, the address and the length of one `i32` that lives through the call.
        unsafe {
            setsockopt(
                self.socket.as_raw_fd(),
                SOL_SOCKET,
                SO_BUSY_POLL,
                std::ptr::from_ref(&value).cast(),
                4,
            ) == 0
        }
    }

    fn set_limit(&mut self, limit: Option<LinkLimit>) -> bool {
        // what is held back goes out at once when the limit is changed or taken off
        if let Some(old) = self.pacing.take() {
            for (_, datagrams, segment) in old.pending {
                if put(
                    &self.socket,
                    &mut self.cut,
                    &mut self.together,
                    &datagrams,
                    segment,
                )
                .is_err()
                {
                    return false;
                }
            }
        }
        self.pacing = limit.map(|limit| Pacing {
            limit,
            pending: VecDeque::new(),
        });
        true
    }

    fn drain(&mut self) -> io::Result<()> {
        while self.pacing.as_ref().is_some_and(|p| !p.pending.is_empty()) {
            self.pump()?;
            std::hint::spin_loop();
        }
        Ok(())
    }

    fn release_due(&mut self) -> io::Result<()> {
        self.pump()
    }

    fn set_receive_buffer(&mut self, bytes: usize) -> bool {
        socket2::SockRef::from(&self.socket)
            .set_recv_buffer_size(bytes)
            .is_ok()
    }

    fn send(&mut self, datagram: &[u8]) -> io::Result<()> {
        self.send_together(datagram, datagram.len().max(1))
    }

    fn send_together(&mut self, datagrams: &[u8], segment: usize) -> io::Result<()> {
        let Some(pacing) = self.pacing.as_mut() else {
            return put(
                &self.socket,
                &mut self.cut,
                &mut self.together,
                datagrams,
                segment,
            );
        };
        // an emulated card: each datagram takes its own time on the wire; those handed to the system together go out together, when the card is done with the last
        let now = Instant::now();
        let together = self.together && datagrams.len() > segment;
        let count = datagrams.chunks(segment.max(1)).count();
        for (i, datagram) in datagrams.chunks(segment.max(1)).enumerate() {
            let mut at = pacing.limit.schedule(now, datagram.len());
            if let Some((last, ..)) = pacing.pending.back() {
                at = at.max(*last); // a card's queue does not reorder
            }
            if !together {
                pacing
                    .pending
                    .push_back((at, datagram.to_vec(), datagram.len().max(1)));
            } else if i + 1 == count {
                pacing.pending.push_back((at, datagrams.to_vec(), segment));
            }
        }
        self.pump()
    }

    fn set_together(&mut self, on: bool) -> bool {
        self.together = on;
        true
    }
    fn try_recv(&mut self, buf: &mut [u8]) -> io::Result<Option<usize>> {
        self.pump()?;
        let started = profile::start();
        let got = self.socket.recv(buf);
        profile::end(
            started,
            if got.is_ok() {
                profile::RECEIVE
            } else {
                profile::EMPTY
            },
        );
        match got {
            Ok(n) => Ok(Some(n)),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                Ok(None)
            }
            Err(e) if port_closed(&e) => Ok(None),
            // Windows says so of a datagram longer than the buffer, which no partner sends: it is gone, and counts as junk
            Err(e) if cfg!(windows) && e.raw_os_error() == Some(10040) => Ok(Some(0)),
            Err(e) => Err(e),
        }
    }
}

/// For measurements: where the time of this process's links goes, step by step. Off (one atomic read a step) unless `profile::ON` is set.
pub mod profile {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    pub static ON: AtomicBool = AtomicBool::new(false);

    /// The steps, in the order `take` gives them: sealing a datagram (the copy and the encryption), the system's send, a system's receive that gave a datagram, one that found nothing, opening a datagram (the
    /// decryption), giving the processor away while waiting, turning received bytes into values.
    pub const STEPS: [&str; 7] = [
        "seal",
        "send",
        "receive",
        "empty poll",
        "open",
        "yield",
        "unpack",
    ];
    pub const SEAL: usize = 0;
    pub const SEND: usize = 1;
    pub const RECEIVE: usize = 2;
    pub const EMPTY: usize = 3;
    pub const OPEN: usize = 4;
    pub const YIELD: usize = 5;
    pub const UNPACK: usize = 6;

    static NANOS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
    static TIMES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

    pub fn start() -> Option<Instant> {
        ON.load(Relaxed).then(Instant::now)
    }

    pub fn end(started: Option<Instant>, step: usize) {
        if let Some(started) = started {
            NANOS[step].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            TIMES[step].fetch_add(1, Relaxed);
        }
    }

    /// Nanoseconds and times of every step since the last call.
    pub fn take() -> [(u64, u64); 7] {
        std::array::from_fn(|i| (NANOS[i].swap(0, Relaxed), TIMES[i].swap(0, Relaxed)))
    }
}

/// What a link did, for the tests and the bench.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinkStats {
    pub sent: u64,
    pub delivered: u64,
    pub retransmitted: u64,
    pub duplicates: u64,
    pub ahead: u64,
    pub rejected: u64,
    pub acks_alone: u64,
}

struct Unacked {
    seq: u64,
    datagram: Vec<u8>,
    sent_at: Instant,
    /// Retransmitted at least once: its acknowledgement says nothing about the round trip (Karn).
    retransmitted: bool,
}

/// One end of a link.
pub struct UdpLink<P> {
    port: P,
    keys: SessionKeys,
    next_seq: u64,
    ack_counter: u64,
    expected: u64,
    peer_ack: u64,
    unacked: VecDeque<Unacked>,
    /// The most messages that may be unacknowledged (`WINDOW` unless set).
    window: usize,
    /// After this many delivered messages with nothing sent that carried their acknowledgement, an acknowledgement goes alone (0, unless set: never).
    ack_every: usize,
    /// Messages delivered since the last datagram that said how many were delivered.
    to_acknowledge: usize,
    /// Messages delivered while something else waited (`send` with a full window, `flush`, `linger`, a wait on another link): handed out by `recv` in order.
    inbox: VecDeque<Vec<u8>>,
    /// Smoothed round trip and its deviation, once measured.
    srtt: Option<Duration>,
    rttvar: Duration,
    /// The timeout now in force (the measured one, doubled by every retransmission since the last acknowledgement).
    rto: Duration,
    /// The lowest the measured timeout may fall to (`RTO_MIN` unless set): on a ring whose acknowledgements ride on the next LAYER's message it decides how many messages are retransmitted although nothing was lost.
    rto_min: Duration,
    /// When the oldest unacknowledged message is retransmitted if nothing acknowledged it by then.
    retransmit_at: Option<Instant>,
    give_up: Duration,
    scratch: Vec<u8>,
    stats: LinkStats,
    /// Set by `take` when the datagram was the partner's (its tag verified): only those count as hearing from it.
    heard: bool,
    /// What answers a partner that is still greeting (a link made by `greet`).
    answer: Option<Answer>,
}

/// The nonce of a datagram: its kind, then its 64-bit number (the sequence number of a data message, the counter of an acknowledgement alone): never the same twice under a key, as each counter only grows.
fn nonce(kind: u8, seq: u64) -> aead::Nonce {
    let mut n = [0_u8; 12];
    n[0] = kind;
    n[4..].copy_from_slice(&seq.to_le_bytes());
    aead::Nonce::assume_unique_for_key(n)
}

fn header(kind: u8, seq: u64, ack: u64) -> [u8; HEADER] {
    let mut h = [0_u8; HEADER];
    h[0] = kind;
    h[1..9].copy_from_slice(&seq.to_le_bytes());
    h[9..17].copy_from_slice(&ack.to_le_bytes());
    h
}

impl<P: DatagramPort> UdpLink<P> {
    pub fn new(port: P, keys: SessionKeys) -> Self {
        Self {
            port,
            keys,
            next_seq: 0,
            ack_counter: 0,
            expected: 0,
            peer_ack: 0,
            unacked: VecDeque::new(),
            window: WINDOW,
            ack_every: 0,
            to_acknowledge: 0,
            inbox: VecDeque::new(),
            srtt: None,
            rttvar: Duration::ZERO,
            rto: RTO_FIRST,
            rto_min: RTO_MIN,
            retransmit_at: None,
            give_up: GIVE_UP,
            scratch: vec![0; HEADER + MAX_PAYLOAD + TAG],
            stats: LinkStats::default(),
            heard: false,
            answer: None,
        }
    }

    /// A link whose ends have greeted each other (`greet`).
    pub fn greeted(port: P, greeted: Greeted) -> Self {
        let mut link = Self::new(port, greeted.keys);
        link.answer = Some(greeted.answer);
        link
    }

    /// How long a wait may last without a message before it ends with `TimedOut` (5 seconds by default).
    pub fn with_give_up(mut self, give_up: Duration) -> Self {
        self.give_up = give_up;
        self
    }

    /// The same, on a link that exists (a node that waits minutes for the others to finish loading their share, then 5 seconds).
    pub fn set_give_up(&mut self, give_up: Duration) {
        self.give_up = give_up;
    }

    pub fn stats(&self) -> LinkStats {
        self.stats
    }

    /// The lowest timeout before a retransmission this link uses (`RTO_MIN`, 300 microseconds, unless set; at most the highest it ever uses). A message lost for real is retransmitted that much later, so it trades the wait after a
    /// loss against the retransmissions of messages whose acknowledgement was only late.
    pub fn set_rto_min(&mut self, minimum: Duration) {
        self.rto_min = minimum.min(RTO_MAX);
        self.rto = self.base_rto();
        if !self.unacked.is_empty() {
            self.retransmit_at = Some(Instant::now() + self.rto);
        }
    }

    /// The most messages that may be unacknowledged (`set_window`).
    pub fn window(&self) -> usize {
        self.window
    }

    /// The most messages that may be unacknowledged (1 to `MAX_WINDOW`; 8 unless set). A message of many datagrams moves at most a window of them in a round trip, so a long one over a link with small datagrams
    /// waits for acknowledgements again and again. The receiver takes any window; a lost datagram sends again everything that is unacknowledged, and a window larger than the receiver's socket buffer loses datagrams.
    pub fn set_window(&mut self, window: usize) -> io::Result<()> {
        if !(1..=MAX_WINDOW).contains(&window) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the window of a datagram link is 1 to MAX_WINDOW messages",
            ));
        }
        self.window = window;
        // more in flight than the usual window needs more room at the receiver, which asks with this call (the two sides of a link are told the same): best effort, the system may give less
        if window > WINDOW {
            self.port.set_receive_buffer(RECEIVE_BUFFER_BYTES);
        }
        Ok(())
    }

    /// Sends an acknowledgement of its own after `messages` delivered ones that no datagram of this side has answered (0, the default: never; an acknowledgement then rides only on this side's next message). A sender
    /// whose window is full of a LONG message moves only when it is acknowledged; if this side is not sending, that is at the sender's retransmission timer. Steps of fewer messages than `messages` are not changed.
    pub fn set_ack_every(&mut self, messages: usize) {
        self.ack_every = messages;
    }

    /// Busy polling of this link's socket (`DatagramPort::set_busy_poll`); 0 puts it back.
    pub fn set_busy_poll(&mut self, micros: u32) -> bool {
        self.port.set_busy_poll(micros)
    }

    /// A transmit limit on this link's port (`LinkLimit`), or none (`DatagramPort::set_limit`).
    pub fn set_limit(&mut self, limit: Option<LinkLimit>) -> bool {
        self.port.set_limit(limit)
    }

    /// Waits until the port has handed every datagram it held back to the network (`DatagramPort::drain`): a node that leaves a step and computes for a while must not leave its message in a limited card's queue.
    pub fn drain(&mut self) -> io::Result<()> {
        self.port.drain()
    }

    /// `DatagramPort::release_due`: a node that waits on another link calls it on this one at every poll, so that what a limited card holds back for this link leaves on time. Nothing on a port with no limit.
    pub fn release_due(&mut self) -> io::Result<()> {
        self.port.release_due()
    }

    /// Seals a datagram of `kind` (the header, the payload encrypted, the tag). `seq` of an acknowledgement alone is its counter (see `nonce`).
    fn seal(&self, kind: u8, seq: u64, payload: &[u8]) -> io::Result<Vec<u8>> {
        let started = profile::start();
        let head = header(kind, seq, self.expected);
        let mut datagram = Vec::with_capacity(HEADER + payload.len() + TAG);
        datagram.extend_from_slice(&head);
        datagram.extend_from_slice(payload);
        let mut body = datagram.split_off(HEADER);
        let tag = self
            .keys
            .send
            .seal_in_place_separate_tag(nonce(kind, seq), aead::Aad::from(head), &mut body)
            .map_err(|_| io::Error::other("sealing failed"))?;
        datagram.extend_from_slice(&body);
        datagram.extend_from_slice(tag.as_ref());
        profile::end(started, profile::SEAL);
        Ok(datagram)
    }

    /// Takes in the datagram of `len` bytes in `scratch`: verifies it, applies its acknowledgement, and returns the delivered payload's range if it is the next message.
    fn take(&mut self, len: usize) -> Option<std::ops::Range<usize>> {
        if len < HEADER + TAG {
            self.stats.rejected += 1;
            return None;
        }
        if self.scratch[..len].starts_with(GREETING_MAGIC) {
            // a partner still greeting did not get this end's last greeting: it is sent once more
            match self
                .answer
                .as_ref()
                .and_then(|a| read_greeting(&a.key, a.place, &self.scratch[..len]).map(|h| (h, a)))
            {
                Some((heard, answer)) => {
                    if heard.waiting && heard.sender == answer.partners {
                        let ready = answer.ready;
                        let _ = self.port.send(&ready);
                    }
                }
                None => self.stats.rejected += 1,
            }
            return None;
        }
        let head: [u8; HEADER] = self.scratch[..HEADER].try_into().ok()?;
        let (kind, seq) = (head[0], u64::from_le_bytes(head[1..9].try_into().ok()?));
        let ack = u64::from_le_bytes(head[9..17].try_into().ok()?);
        let started = profile::start();
        let opened = self.keys.recv.open_in_place(
            nonce(kind, seq),
            aead::Aad::from(head),
            &mut self.scratch[HEADER..len],
        );
        profile::end(started, profile::OPEN);
        let Ok(plain) = opened else {
            self.stats.rejected += 1;
            return None;
        };
        let plain_len = plain.len();
        self.heard = true;
        // The peer delivered `ack` of our messages: they need no more retransmissions. A larger `ack` than we sent is nonsense: ignore it.
        if ack > self.peer_ack && ack <= self.next_seq {
            self.peer_ack = ack;
            let now = Instant::now();
            let mut sample = None;
            while let Some(u) = self.unacked.front().filter(|u| u.seq < ack) {
                if !u.retransmitted {
                    sample = Some(now.duration_since(u.sent_at));
                }
                self.unacked.pop_front();
            }
            if let Some(sample) = sample {
                self.measured(sample);
            }
            // Progress: the timeout falls back and restarts for what is still unacknowledged.
            self.rto = self.base_rto();
            self.retransmit_at = (!self.unacked.is_empty()).then(|| now + self.rto);
        }
        match kind {
            DATA if seq == self.expected => {
                self.expected += 1;
                self.stats.delivered += 1;
                self.to_acknowledge += 1;
                if self.ack_every > 0 && self.to_acknowledge >= self.ack_every {
                    // best effort, like every acknowledgement: a lost one is made up by the next datagram
                    let _ = self.send_ack_alone();
                }
                Some(HEADER..HEADER + plain_len)
            }
            DATA if seq < self.expected => {
                self.stats.duplicates += 1;
                // Our acknowledgement of it was lost: say it again, alone.
                let _ = self.send_ack_alone();
                None
            }
            DATA => {
                self.stats.ahead += 1;
                None
            }
            _ => None,
        }
    }

    /// A measured round trip (RFC 6298: gains 1/8 and 1/4).
    fn measured(&mut self, sample: Duration) {
        match self.srtt {
            None => {
                self.srtt = Some(sample);
                self.rttvar = sample / 2;
            }
            Some(srtt) => {
                let deviation = srtt.abs_diff(sample);
                self.rttvar = (self.rttvar * 3 + deviation) / 4;
                self.srtt = Some((srtt * 7 + sample) / 8);
            }
        }
    }

    /// The timeout before a first retransmission: what the link has measured, within the bounds.
    fn base_rto(&self) -> Duration {
        self.srtt
            .map_or(RTO_FIRST, |srtt| srtt + self.rttvar * 4)
            .clamp(self.rto_min, RTO_MAX)
    }

    fn send_ack_alone(&mut self) -> io::Result<()> {
        let datagram = self.seal(ACK, self.ack_counter, &[])?;
        self.ack_counter += 1;
        self.to_acknowledge = 0;
        self.stats.acks_alone += 1;
        self.port.send(&datagram)
    }

    fn retransmit(&mut self) -> io::Result<()> {
        for u in &mut self.unacked {
            u.retransmitted = true;
            self.port.send(&u.datagram)?;
            self.stats.retransmitted += 1;
        }
        Ok(())
    }

    /// One turn of the link's work, never waiting: takes in the datagrams that have arrived (messages go to the inbox) and, if the oldest unacknowledged message is overdue, retransmits and doubles the timeout.
    /// Returns whether a datagram of the partner was taken in (one whose tag does not verify is not: junk from its address keeps no wait alive). A node that waits on one link calls this on its others.
    pub fn service(&mut self) -> io::Result<bool> {
        let mut any = false;
        for _ in 0..64 {
            let mut buf = std::mem::take(&mut self.scratch);
            let got = self.port.try_recv(&mut buf);
            self.scratch = buf;
            let Some(len) = got? else { break };
            let message = self.take(len);
            any |= std::mem::take(&mut self.heard);
            if let Some(range) = message {
                self.inbox.push_back(self.scratch[range].to_vec());
                // A message is what a wait is for: hand it over now rather than poll once more for nothing (a failed read costs a system call).
                break;
            }
        }
        // Before anything is sent again, all that has arrived is read: an acknowledgement may wait behind the partner's own messages, which a node that has just computed finds first (PERF-267).
        if self.retransmit_at.is_some_and(|t| Instant::now() >= t) {
            for _ in 0..4 * MAX_WINDOW {
                let mut buf = std::mem::take(&mut self.scratch);
                let got = self.port.try_recv(&mut buf);
                self.scratch = buf;
                let Some(len) = got? else { break };
                let message = self.take(len);
                any |= std::mem::take(&mut self.heard);
                if let Some(range) = message {
                    self.inbox.push_back(self.scratch[range].to_vec());
                }
            }
        }
        if self.retransmit_at.is_some_and(|t| Instant::now() >= t) {
            self.retransmit()?;
            self.rto = (self.rto * 2).min(RTO_MAX);
            self.retransmit_at = Some(Instant::now() + self.rto);
        }
        Ok(any)
    }

    /// Waits until `done` says so, servicing the link (and, through `others`, whatever else the caller has to service): polls, and yields the CPU after `SPIN` without a datagram; ends with `TimedOut` after `give_up`.
    fn wait_until(
        &mut self,
        others: &mut dyn FnMut() -> io::Result<()>,
        done: impl Fn(&Self) -> bool,
    ) -> io::Result<()> {
        self.wait_until_idle(others, &mut || {}, done)
    }

    /// `wait_until` that also calls `idle` at every poll that found nothing: a few microseconds of the caller's own work between two looks at the socket (PERF-196: reading the next layer's weights ahead while the
    /// node waits for the exchange).
    fn wait_until_idle(
        &mut self,
        others: &mut dyn FnMut() -> io::Result<()>,
        idle: &mut dyn FnMut(),
        done: impl Fn(&Self) -> bool,
    ) -> io::Result<()> {
        let (started, mut quiet_since, mut others_at) =
            (Instant::now(), Instant::now(), Instant::now());
        while !done(self) {
            if self.service()? {
                quiet_since = Instant::now();
            } else {
                idle();
                // The other links are serviced now and then, not at every poll: each poll of one is a system call that competes with the delivery of what is waited for (PERF-188: twice the step at 4 nodes).
                if others_at.elapsed() >= OTHERS_EVERY {
                    others()?;
                    others_at = Instant::now();
                }
                let quiet = quiet_since.elapsed();
                if quiet > IDLE {
                    std::thread::sleep(Duration::from_millis(1));
                } else if quiet > SPIN {
                    let yielded = profile::start();
                    std::thread::yield_now();
                    profile::end(yielded, profile::YIELD);
                }
                if started.elapsed() > self.give_up {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "the peer of a datagram link did not answer",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Sends `payload` as the next message (at most `MAX_PAYLOAD` bytes). With a full window it waits for acknowledgements, retransmitting.
    pub fn send(&mut self, payload: &[u8]) -> io::Result<()> {
        if payload.len() > MAX_PAYLOAD {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a message of a datagram link is at most MAX_PAYLOAD bytes",
            ));
        }
        self.wait_until(&mut || Ok(()), |l| l.unacked.len() < l.window)?;
        let seq = self.next_seq;
        self.next_seq += 1;
        let datagram = self.seal(DATA, seq, payload)?;
        // the datagram says how many of the peer's messages were delivered
        self.to_acknowledge = 0;
        self.port.send(&datagram)?;
        self.stats.sent += 1;
        if self.unacked.is_empty() {
            self.retransmit_at = Some(Instant::now() + self.rto);
        }
        self.unacked.push_back(Unacked {
            seq,
            datagram,
            sent_at: Instant::now(),
            retransmitted: false,
        });
        Ok(())
    }

    /// Sends each of `payloads` as the next message, as `send` one after the other would, but hands the system as many as the window lets in one call (`DatagramPort::send_together`): those as long as the first of
    /// their call, and one shorter to end it.
    pub fn send_all<'a>(&mut self, payloads: impl IntoIterator<Item = &'a [u8]>) -> io::Result<()> {
        let mut payloads = payloads.into_iter().peekable();
        let mut batch = Vec::new();
        while payloads.peek().is_some() {
            self.wait_until(&mut || Ok(()), |l| l.unacked.len() < l.window)?;
            batch.clear();
            let mut segment = 0;
            while let Some(&payload) = payloads.peek() {
                if payload.len() > MAX_PAYLOAD {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "a message of a datagram link is at most MAX_PAYLOAD bytes",
                    ));
                }
                let len = HEADER + payload.len() + TAG;
                if segment > 0
                    && (len > segment
                        || self.unacked.len() >= self.window
                        || batch.len() / segment >= MOST_TOGETHER
                        || batch.len() + len > MOST_BYTES_TOGETHER)
                {
                    break;
                }
                payloads.next();
                let seq = self.next_seq;
                self.next_seq += 1;
                let datagram = self.seal(DATA, seq, payload)?;
                if segment == 0 {
                    segment = len;
                }
                batch.extend_from_slice(&datagram);
                self.stats.sent += 1;
                if self.unacked.is_empty() {
                    self.retransmit_at = Some(Instant::now() + self.rto);
                }
                self.unacked.push_back(Unacked {
                    seq,
                    datagram,
                    sent_at: Instant::now(),
                    retransmitted: false,
                });
                if len < segment {
                    break;
                }
            }
            // the datagrams say how many of the peer's messages were delivered
            self.to_acknowledge = 0;
            self.port.send_together(&batch, segment)?;
        }
        Ok(())
    }

    /// For measurements: whether `send_all` hands several datagrams to the system in one call (the default) or one each.
    pub fn set_together(&mut self, on: bool) -> bool {
        self.port.set_together(on)
    }

    /// Waits for the next message of the peer and puts it in `out` (replacing what was there). Retransmits what is unacknowledged while it waits.
    pub fn recv(&mut self, out: &mut Vec<u8>) -> io::Result<()> {
        self.recv_serving(out, &mut || Ok(()))
    }

    /// `recv` that calls `others` whenever it has nothing to do, for a node that has other links to `service` while it waits on this one.
    pub fn recv_serving(
        &mut self,
        out: &mut Vec<u8>,
        others: &mut dyn FnMut() -> io::Result<()>,
    ) -> io::Result<()> {
        self.wait_until(others, |l| !l.inbox.is_empty())?;
        *out = self.inbox.pop_front().expect("a message was waited for");
        Ok(())
    }

    /// `recv_serving` that also calls `idle` at every poll that found nothing (see `wait_until_idle`).
    pub fn recv_serving_idle(
        &mut self,
        out: &mut Vec<u8>,
        others: &mut dyn FnMut() -> io::Result<()>,
        idle: &mut dyn FnMut(),
    ) -> io::Result<()> {
        self.wait_until_idle(others, idle, |l| !l.inbox.is_empty())?;
        *out = self.inbox.pop_front().expect("a message was waited for");
        Ok(())
    }

    /// One step of a lock-step exchange: sends `payload`, then waits for the peer's message of the step.
    pub fn swap(&mut self, payload: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
        self.send(payload)?;
        self.recv(out)
    }

    /// Acknowledges what was delivered (the last message of an exchange has no message of ours to ride on) and waits until everything sent has been acknowledged, so that no message is left to retransmit after the
    /// link is dropped.
    pub fn flush(&mut self) -> io::Result<()> {
        self.acknowledge()?;
        self.wait_until(&mut || Ok(()), |l| l.unacked.is_empty())
    }

    /// The next message if one has arrived, without waiting.
    pub fn try_take(&mut self) -> io::Result<Option<Vec<u8>>> {
        if self.inbox.is_empty() {
            self.service()?;
        }
        Ok(self.inbox.pop_front())
    }

    /// Tells the peer, in a datagram of its own, how many of its messages were delivered. A node with several links acknowledges on all of them and only then waits (`unacknowledged` on each, `service` meanwhile):
    /// `flush` on one link after the other would leave each waiting for a peer that is flushing a third.
    pub fn acknowledge(&mut self) -> io::Result<()> {
        self.send_ack_alone()
    }

    /// Messages sent and not yet acknowledged by the peer.
    pub fn unacknowledged(&self) -> usize {
        self.unacked.len()
    }

    /// Keeps answering the peer for `duration` (a retransmission whose acknowledgement was lost gets it again): the last acknowledgement of an exchange can be lost, and a side that has stopped listening leaves the
    /// other retransmitting into the void. A link that goes on exchanging never needs this.
    pub fn linger(&mut self, duration: Duration) -> io::Result<()> {
        let until = Instant::now() + duration;
        while Instant::now() < until {
            if !self.service()? {
                std::thread::yield_now();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl SessionKeys {
    /// For tests: keys of one and the same session.
    pub(crate) fn from_secret(secret: &[u8], role: Role) -> io::Result<Self> {
        Self::for_session(secret, b"a test", role)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

    fn ports(faults: Faults) -> (Port, Port) {
        let (a_to_b, b_from_a) = channel();
        let (b_to_a, a_from_b) = channel();
        let mk = |to, from, seed| Port {
            to,
            from,
            faults,
            state: seed,
            held: None,
            wire: Vec::new(),
        };
        (
            mk(a_to_b, a_from_b, faults.seed),
            mk(b_to_a, b_from_a, faults.seed + 1),
        )
    }

    const FIRST: LinkPlace = LinkPlace {
        me: 0,
        partner: 1,
        nodes: 2,
    };
    const SECOND: LinkPlace = LinkPlace {
        me: 1,
        partner: 0,
        nodes: 2,
    };

    /// The two ends greet each other over `faults` and make their links.
    fn greeted_pair(faults: Faults) -> (UdpLink<Port>, UdpLink<Port>) {
        let (a, b) = ports(faults);
        let end = |place, port| {
            std::thread::spawn(move || {
                let mut link = [(place, port)];
                let greeted = greet(&mut link, &[7_u8; 32], Duration::from_secs(20))
                    .unwrap()
                    .pop()
                    .unwrap();
                let [(_, port)] = link;
                UdpLink::greeted(port, greeted).with_give_up(Duration::from_secs(20))
            })
        };
        let (a, b) = (end(FIRST, a), end(SECOND, b));
        (a.join().unwrap(), b.join().unwrap())
    }

    #[test]
    fn two_ends_greet_through_loss_and_every_run_has_keys_of_its_own() {
        let mut sealed = Vec::new();
        for seed in 0..6 {
            let faults = Faults {
                drop_percent: 30,
                duplicate_percent: 20,
                reorder_percent: 20,
                seed: 11 + seed,
            };
            let (mut a, mut b) = greeted_pair(faults);
            let flushed = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let flushed_b = flushed.clone();
            let other = std::thread::spawn(move || {
                let mut got = Vec::new();
                for k in 0..40_u8 {
                    b.swap(&[k, 2], &mut got).unwrap();
                    assert_eq!(got, [k, 1]);
                }
                b.flush().unwrap();
                finish_together(&mut b, &flushed_b);
            });
            let mut got = Vec::new();
            for k in 0..40_u8 {
                a.swap(&[k, 1], &mut got).unwrap();
                assert_eq!(got, [k, 2]);
            }
            sealed.push(a.seal(DATA, 0, b"the same words").unwrap());
            a.flush().unwrap();
            finish_together(&mut a, &flushed);
            other.join().unwrap();
        }
        for i in 0..sealed.len() {
            for j in 0..i {
                assert_ne!(
                    sealed[i][HEADER..],
                    sealed[j][HEADER..],
                    "runs {i} and {j} share a key"
                );
            }
        }
    }

    #[test]
    fn the_same_secret_gives_other_keys_to_another_link() {
        let seal = |session: &[u8]| {
            let (port, _) = ports(CLEAN);
            UdpLink::new(
                port,
                SessionKeys::for_session(&[7_u8; 32], session, Role::Initiator).unwrap(),
            )
            .seal(DATA, 0, b"the same words")
            .unwrap()
        };
        assert_ne!(seal(b"nodes 0 and 1"), seal(b"nodes 2 and 3"));
        assert_eq!(seal(b"nodes 0 and 1"), seal(b"nodes 0 and 1"));
    }

    #[test]
    fn greetings_of_another_run_secret_or_link_open_nothing() {
        // the greetings an end sent in an earlier run, recorded
        let (a, b) = ports(CLEAN);
        let ran = std::thread::spawn(move || {
            let mut link = [(SECOND, b)];
            greet(&mut link, &[7_u8; 32], Duration::from_secs(20)).unwrap();
            let [(_, port)] = link;
            port.wire
        });
        let mut link = [(FIRST, a)];
        greet(&mut link, &[7_u8; 32], Duration::from_secs(20)).unwrap();
        let recorded = ran.join().unwrap();
        // played back to an end of a new run, nobody alive behind them
        let (port, mut ghost) = ports(CLEAN);
        for datagram in &recorded {
            ghost.send(datagram).unwrap();
        }
        let mut link = [(FIRST, port)];
        let why = greet(&mut link, &[7_u8; 32], Duration::from_millis(250))
            .err()
            .unwrap();
        assert_eq!(why.kind(), io::ErrorKind::TimedOut, "{why}");
        // another secret, and another size of ring, said so
        for (secret, place) in [
            ([8_u8; 32], SECOND),
            ([7_u8; 32], LinkPlace { nodes: 4, ..SECOND }),
        ] {
            let (a, b) = ports(CLEAN);
            let other = std::thread::spawn(move || {
                greet(&mut [(place, b)], &secret, Duration::from_millis(400)).is_err()
            });
            let why = greet(&mut [(FIRST, a)], &[7_u8; 32], Duration::from_millis(400))
                .err()
                .unwrap();
            assert!(why.to_string().contains("not with this secret"), "{why}");
            assert!(other.join().unwrap());
        }
    }

    #[test]
    fn a_link_in_use_answers_a_partner_that_missed_the_last_greeting() {
        let (mut a, _b) = greeted_pair(CLEAN);
        let answer = a.answer.as_ref().unwrap();
        let (key, partners, ready) = (answer.key.clone(), answer.partners, answer.ready);
        let before = a.port.wire.len();
        for (waiting, sender, answered) in [
            (true, partners, true),
            (false, partners, false),
            (true, [9; 16], false),
        ] {
            let said = greeting(&key, SECOND, waiting, &sender, None);
            a.scratch[..said.len()].copy_from_slice(&said);
            let sent = a.port.wire.len();
            assert!(a.take(said.len()).is_none());
            assert_eq!(a.port.wire.len() > sent, answered);
        }
        assert_eq!(a.port.wire[before], ready);
        assert_eq!(a.stats().rejected, 0);
    }

    /// A port that has junk to hand over at every look.
    struct Junk;

    impl DatagramPort for Junk {
        fn send(&mut self, _: &[u8]) -> io::Result<()> {
            Ok(())
        }
        fn try_recv(&mut self, buf: &mut [u8]) -> io::Result<Option<usize>> {
            buf[..100].fill(0);
            Ok(Some(100))
        }
    }

    #[test]
    fn junk_from_a_partners_address_does_not_keep_a_wait_alive() {
        let mut a = UdpLink::new(
            Junk,
            SessionKeys::from_secret(&[7_u8; 32], Role::Initiator).unwrap(),
        )
        .with_give_up(Duration::from_millis(100));
        let waiting = std::thread::spawn(move || a.recv(&mut Vec::new()).err().unwrap().kind());
        let began = Instant::now();
        while !waiting.is_finished() {
            assert!(
                began.elapsed() < Duration::from_secs(10),
                "the wait never gave up"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(waiting.join().unwrap(), io::ErrorKind::TimedOut);
    }

    #[test]
    fn over_real_sockets_a_greeted_pair_exchanges_and_drops_a_datagram_too_long() {
        let sockets: Vec<std::net::UdpSocket> = (0..2)
            .map(|_| std::net::UdpSocket::bind("127.0.0.1:0").unwrap())
            .collect();
        let stray = sockets[1].try_clone().unwrap();
        sockets[0]
            .connect(sockets[1].local_addr().unwrap())
            .unwrap();
        sockets[1]
            .connect(sockets[0].local_addr().unwrap())
            .unwrap();
        let mut ends = sockets.into_iter().enumerate().map(|(me, socket)| {
            std::thread::spawn(move || {
                greet_sockets(
                    me,
                    2,
                    vec![(1 - me, socket)],
                    &[7_u8; 32],
                    Duration::from_secs(20),
                )
                .unwrap()
                .pop()
                .unwrap()
                .1
            })
        });
        let (a, b) = (ends.next().unwrap(), ends.next().unwrap());
        let (mut a, mut b) = (a.join().unwrap(), b.join().unwrap());
        // longer than any datagram of a link, from the partner's own address
        let _ = stray.send(&vec![0_u8; 63_000]);
        a.send(b"after it").unwrap();
        let mut got = Vec::new();
        b.recv(&mut got).unwrap();
        assert_eq!(got, b"after it");
        b.send(b"and back").unwrap();
        a.recv(&mut got).unwrap();
        assert_eq!(got, b"and back");
    }

    /// What a test port does to the datagrams it sends: a deterministic generator decides.
    #[derive(Clone, Copy)]
    struct Faults {
        drop_percent: u64,
        duplicate_percent: u64,
        reorder_percent: u64,
        seed: u64,
    }

    struct Port {
        to: Sender<Vec<u8>>,
        from: Receiver<Vec<u8>>,
        faults: Faults,
        state: u64,
        held: Option<Vec<u8>>,
        /// Everything this side sent, as the wire saw it (for the replay and tamper tests).
        wire: Vec<Vec<u8>>,
    }

    impl Port {
        fn roll(&mut self) -> u64 {
            self.state = self
                .state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.state >> 33) % 100
        }
    }

    impl DatagramPort for Port {
        fn send(&mut self, datagram: &[u8]) -> io::Result<()> {
            self.wire.push(datagram.to_vec());
            if self.roll() < self.faults.drop_percent {
                return Ok(());
            }
            let mut copies = vec![datagram.to_vec()];
            if self.roll() < self.faults.duplicate_percent {
                copies.push(datagram.to_vec());
            }
            for copy in copies {
                if self.roll() < self.faults.reorder_percent {
                    // Hold this one back and let the next overtake it.
                    if let Some(old) = self.held.replace(copy) {
                        let _ = self.to.send(old);
                    }
                } else {
                    let _ = self.to.send(copy);
                    if let Some(old) = self.held.take() {
                        let _ = self.to.send(old);
                    }
                }
            }
            Ok(())
        }
        fn try_recv(&mut self, buf: &mut [u8]) -> io::Result<Option<usize>> {
            match self.from.try_recv() {
                Ok(d) => {
                    buf[..d.len()].copy_from_slice(&d);
                    Ok(Some(d.len()))
                }
                // A held-back datagram is released when the wire is otherwise quiet; a peer that has gone is silence, as it is on a real network.
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => {
                    if let Some(old) = self.held.take() {
                        let _ = self.to.send(old);
                    }
                    Ok(None)
                }
            }
        }
    }

    fn pair(faults: Faults) -> (UdpLink<Port>, UdpLink<Port>) {
        let (a_to_b, b_from_a) = channel();
        let (b_to_a, a_from_b) = channel();
        let secret = [7_u8; 32];
        let mk = |to, from, seed| Port {
            to,
            from,
            faults,
            state: seed,
            held: None,
            wire: Vec::new(),
        };
        (
            UdpLink::new(
                mk(a_to_b, a_from_b, faults.seed),
                SessionKeys::from_secret(&secret, Role::Initiator).unwrap(),
            ),
            UdpLink::new(
                mk(b_to_a, b_from_a, faults.seed + 1),
                SessionKeys::from_secret(&secret, Role::Responder).unwrap(),
            ),
        )
    }

    const CLEAN: Faults = Faults {
        drop_percent: 0,
        duplicate_percent: 0,
        reorder_percent: 0,
        seed: 1,
    };

    /// The end of a run over a lossy wire. An end that leaves as soon as its own `flush` has returned can take with it the only end able to acknowledge the other's last message again (that
    /// acknowledgement may have been lost): the other then retransmits into the void until `give_up` and the test fails by chance (3 runs in 56 of the greeting test on a laptop, and once in CI).
    /// So after its `flush` each end goes on answering until both have flushed, and for 20 seconds at most.
    fn finish_together(link: &mut UdpLink<Port>, flushed: &std::sync::atomic::AtomicUsize) {
        use std::sync::atomic::Ordering::SeqCst;
        flushed.fetch_add(1, SeqCst);
        let started = Instant::now();
        while flushed.load(SeqCst) < 2 && started.elapsed() < Duration::from_secs(20) {
            link.linger(Duration::from_millis(20)).unwrap();
        }
    }

    /// The messages of a lock-step exchange of `steps` steps: step `k` sends `64 + k % 900` bytes of a pattern from each side; the receiver checks every byte.
    fn exchange(faults: Faults, steps: usize) -> (LinkStats, LinkStats) {
        let (mut a, mut b) = pair(faults);
        let payload = |side: u8, k: usize| -> Vec<u8> {
            (0..64 + k % 900).map(|i| (i + k) as u8 ^ side).collect()
        };
        let flushed = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let flushed_b = flushed.clone();
        let tb = std::thread::spawn(move || {
            let mut got = Vec::new();
            for k in 0..steps {
                b.swap(&payload(2, k), &mut got).unwrap();
                assert_eq!(got, payload(1, k), "B, step {k}");
            }
            b.flush().unwrap();
            finish_together(&mut b, &flushed_b);
            b.stats()
        });
        let mut got = Vec::new();
        for k in 0..steps {
            a.swap(&payload(1, k), &mut got).unwrap();
            assert_eq!(got, payload(2, k), "A, step {k}");
        }
        a.flush().unwrap();
        finish_together(&mut a, &flushed);
        (a.stats(), tb.join().unwrap())
    }

    /// Several messages sent in one call, over real sockets on the loopback: the system cuts them (or the port sends them one by one) and each arrives as its own message, in order, with the others' bytes untouched.
    #[test]
    fn messages_sent_together_over_real_sockets_arrive_one_by_one() {
        let sockets: Vec<std::net::UdpSocket> = (0..2)
            .map(|_| std::net::UdpSocket::bind("127.0.0.1:0").unwrap())
            .collect();
        let addresses: Vec<_> = sockets.iter().map(|s| s.local_addr().unwrap()).collect();
        let mut links: Vec<UdpLink<ConnectedUdp>> = sockets
            .into_iter()
            .zip([(Role::Initiator, 1), (Role::Responder, 0)])
            .map(|(socket, (role, other))| {
                socket.connect(addresses[other]).unwrap();
                UdpLink::new(
                    ConnectedUdp::new(socket).unwrap(),
                    SessionKeys::from_secret(&[7_u8; 32], role).unwrap(),
                )
            })
            .collect();
        let mut b = links.pop().unwrap();
        let mut a = links.pop().unwrap();
        a.set_window(64).unwrap();
        b.set_window(64).unwrap();
        // three whole pieces and a short one, then pieces of other sizes, then one alone
        for (round, (len, piece)) in [(3_100, 1_000), (5_000, 700), (100, 1_000), (20_000, 1_400)]
            .into_iter()
            .cycle()
            .take(24)
            .enumerate()
        {
            let bytes: Vec<u8> = (0..len).map(|i| (i * 31 + round) as u8).collect();
            a.send_all(bytes.chunks(piece)).unwrap();
            let mut got = Vec::new();
            let mut part = Vec::new();
            while got.len() < bytes.len() {
                b.recv(&mut part).unwrap();
                got.extend_from_slice(&part);
            }
            assert_eq!(got, bytes, "round {round}");
            b.send(&[round as u8]).unwrap();
            a.recv(&mut part).unwrap();
            assert_eq!(part, [round as u8]);
        }
        assert_eq!(a.stats().rejected + b.stats().rejected, 0);
    }

    #[test]
    fn a_lock_step_exchange_delivers_every_message_once_in_order() {
        let (a, b) = exchange(CLEAN, 300);
        assert_eq!((a.delivered, b.delivered), (300, 300));
        assert_eq!((a.rejected, b.rejected), (0, 0));
        // Nothing is lost, so a retransmission is a message that a descheduled test thread kept waiting past its timeout: a few at most.
        assert!(a.retransmitted + b.retransmitted <= 30, "{a:?} {b:?}");
    }

    #[test]
    fn the_exchange_completes_exactly_through_loss_duplication_and_reordering() {
        for (drop, dup, reorder, seed) in [
            (10, 0, 0, 3),
            (30, 0, 0, 5),
            (0, 25, 0, 7),
            (0, 0, 25, 9),
            (20, 20, 20, 11),
        ] {
            let faults = Faults {
                drop_percent: drop,
                duplicate_percent: dup,
                reorder_percent: reorder,
                seed,
            };
            let (a, b) = exchange(faults, 120);
            assert_eq!(
                (a.delivered, b.delivered),
                (120, 120),
                "faults {drop}/{dup}/{reorder}"
            );
            if drop > 0 {
                assert!(
                    a.retransmitted + b.retransmitted > 0,
                    "loss {drop} with no retransmission"
                );
            }
        }
    }

    /// A prompt's long messages (200 datagrams each way before either side reads) with a window of 64 datagrams and an acknowledgement every 16 (PERF-242), through loss, duplication and
    /// reordering: every datagram arrives once and in order, step after step.
    #[test]
    fn long_messages_with_a_wide_window_complete_exactly_through_faults() {
        for (drop_percent, duplicate_percent, reorder_percent, seed) in
            [(0, 0, 0, 1), (3, 0, 0, 3), (5, 5, 5, 11)]
        {
            let (mut a, mut b) = pair(Faults {
                drop_percent,
                duplicate_percent,
                reorder_percent,
                seed,
            });
            for link in [&mut a, &mut b] {
                link.set_window(64).unwrap();
                link.set_ack_every(16);
            }
            let flushed = std::sync::atomic::AtomicUsize::new(0);
            let run = |link: &mut UdpLink<Port>, mine: u8, theirs: u8| {
                let mut got = Vec::new();
                for step in 0..3_u8 {
                    for k in 0..200_u8 {
                        link.send(&[mine, step, k]).unwrap();
                    }
                    for k in 0..200_u8 {
                        link.recv(&mut got).unwrap();
                        assert_eq!(got, [theirs, step, k]);
                    }
                }
                link.flush().unwrap();
                finish_together(link, &flushed);
            };
            std::thread::scope(|scope| {
                scope.spawn(|| run(&mut b, 2, 1));
                run(&mut a, 1, 2);
            });
            assert_eq!(
                (a.stats().delivered, b.stats().delivered),
                (600, 600),
                "faults {drop_percent}/{duplicate_percent}/{reorder_percent}"
            );
        }
    }

    /// A partner that is not listening yet (its program starts seconds later than the others): the ICMP answers of what is sent to its closed port do not end the link, and the message arrives when it appears. On Linux
    /// that answer is "connection refused", which ended the link until 2026-11-27 (a ring whose 16 programs started over 8 seconds did not form).
    #[test]
    fn a_partner_that_is_not_listening_yet_gets_the_message_when_it_does() {
        let port = std::net::UdpSocket::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let socket = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        socket.connect(("127.0.0.1", port)).unwrap();
        let mine = socket.local_addr().unwrap();
        let secret = [7_u8; 32];
        let mut a = UdpLink::new(
            ConnectedUdp::new(socket).unwrap(),
            SessionKeys::from_secret(&secret, Role::Initiator).unwrap(),
        );
        a.set_rto_min(Duration::from_millis(2));
        a.send(b"hello").unwrap();
        let until = Instant::now() + Duration::from_millis(150);
        while Instant::now() < until {
            a.service().unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        let other = std::net::UdpSocket::bind(("127.0.0.1", port)).unwrap();
        other.connect(mine).unwrap();
        let mut b = UdpLink::new(
            ConnectedUdp::new(other).unwrap(),
            SessionKeys::from_secret(&secret, Role::Responder).unwrap(),
        );
        let sender = std::thread::spawn(move || {
            let until = Instant::now() + Duration::from_secs(3);
            while a.unacknowledged() > 0 && Instant::now() < until {
                a.service().unwrap();
                std::thread::sleep(Duration::from_millis(1));
            }
            a
        });
        let mut got = Vec::new();
        b.set_give_up(Duration::from_secs(3));
        b.recv(&mut got).unwrap();
        assert_eq!(got, b"hello");
        b.acknowledge().unwrap();
        // A's timer has doubled to its highest (250 ms) while it met nobody: B answers its next copy too
        b.linger(Duration::from_millis(600)).unwrap();
        assert_eq!(sender.join().unwrap().unacknowledged(), 0);
    }

    #[test]
    fn a_tampered_or_foreign_datagram_is_rejected_and_never_delivered() {
        let (mut a, mut b) = pair(CLEAN);
        a.send(b"the first message").unwrap();
        // The datagram as sent: flip a bit of the payload, of the header, of the tag; hand it to B's receiving end by hand.
        let sent = a.port.wire[0].clone();
        for at in [HEADER + 2, 3, sent.len() - 1] {
            let mut bad = sent.clone();
            bad[at] ^= 1;
            b.scratch[..bad.len()].copy_from_slice(&bad);
            assert!(b.take(bad.len()).is_none(), "byte {at}");
        }
        assert_eq!(b.stats().rejected, 3);
        // A datagram under another secret.
        let other = SessionKeys::from_secret(&[9_u8; 32], Role::Initiator).unwrap();
        let (c, _) = pair(CLEAN);
        let mut foreign = UdpLink::new(c.port, other);
        foreign.send(b"hello").unwrap();
        let alien = foreign.port.wire[0].clone();
        b.scratch[..alien.len()].copy_from_slice(&alien);
        assert!(b.take(alien.len()).is_none());
        // The real one still goes through (the bad copies changed nothing).
        let mut got = Vec::new();
        b.recv(&mut got).unwrap();
        assert_eq!(got, b"the first message");
    }

    #[test]
    fn a_replayed_datagram_is_not_delivered_again_and_a_reflected_one_is_not_accepted() {
        let (mut a, mut b) = pair(CLEAN);
        a.send(b"one").unwrap();
        let mut got = Vec::new();
        b.recv(&mut got).unwrap();
        // The same datagram again: a duplicate, answered by an acknowledgement alone, never delivered.
        let again = a.port.wire[0].clone();
        b.scratch[..again.len()].copy_from_slice(&again);
        assert!(b.take(again.len()).is_none());
        assert_eq!(b.stats().duplicates, 1);
        assert_eq!(b.stats().delivered, 1);
        // A's own datagram reflected back to A: A's receive key is the other direction's, so it does not open.
        a.scratch[..again.len()].copy_from_slice(&again);
        assert!(a.take(again.len()).is_none());
        assert_eq!(a.stats().rejected, 1);
    }

    #[test]
    fn the_acknowledgements_ride_on_the_next_messages_and_the_window_is_bounded() {
        let (mut a, mut b) = pair(CLEAN);
        let mut got = Vec::new();
        // Eight messages unacknowledged is the window: the ninth waits for B, which acknowledges by delivering and answering.
        let tb = std::thread::spawn(move || {
            for _ in 0..20 {
                b.recv(&mut got).unwrap();
                b.send(b"reply").unwrap();
            }
            b.flush().unwrap();
        });
        for k in 0..20_u8 {
            a.send(&[k]).unwrap();
            assert!(a.unacked.len() <= WINDOW);
        }
        let mut reply = Vec::new();
        for _ in 0..20 {
            a.recv(&mut reply).unwrap();
        }
        a.flush().unwrap();
        tb.join().unwrap();
        assert!(a.unacked.is_empty());
    }

    /// A long message to a peer that only listens: with acknowledgements only on the peer's data the sender moves at its retransmission timer, with `set_ack_every` it moves at once and sends nothing again.
    #[test]
    fn a_receiver_that_sends_nothing_acknowledges_on_its_own_when_told_to() {
        let run = |ack_every: usize, window: usize| {
            let (mut a, mut b) = pair(CLEAN);
            // a timer far above the test's own scheduling hiccups: what is sent again is sent because nothing acknowledged it
            a.set_rto_min(Duration::from_millis(50));
            a.set_window(window).unwrap();
            b.set_ack_every(ack_every);
            let tb = std::thread::spawn(move || {
                let mut got = Vec::new();
                for k in 0..60_u8 {
                    b.recv(&mut got).unwrap();
                    assert_eq!(got, [k]);
                }
                let acks = b.stats().acks_alone;
                b.linger(Duration::from_millis(200)).unwrap();
                acks
            });
            let started = Instant::now();
            for k in 0..60_u8 {
                a.send(&[k]).unwrap();
            }
            let took = started.elapsed();
            let again = a.stats().retransmitted;
            (took, again, tb.join().unwrap())
        };
        assert!(
            run(0, 8).1 > 0,
            "with no acknowledgement of its own the window opens only at the sender's timer"
        );
        let (took, again, acks) = run(3, 8);
        assert_eq!(again, 0, "{took:?}");
        assert!(
            (18..=20).contains(&acks),
            "one acknowledgement every 3 messages: {acks}"
        );
        assert!(
            pair(CLEAN).0.set_window(0).is_err()
                && pair(CLEAN).0.set_window(MAX_WINDOW + 1).is_err()
        );
    }

    /// A lock-step exchange of warm-up swaps (acknowledgements within microseconds, so the timeout falls to its minimum), then a message whose answer, and so whose acknowledgement, comes `delay` late: what A retransmitted.
    fn a_late_answer(minimum: Option<Duration>, delay: Duration) -> LinkStats {
        let (mut a, mut b) = pair(CLEAN);
        if let Some(minimum) = minimum {
            a.set_rto_min(minimum);
        }
        let tb = std::thread::spawn(move || {
            let mut got = Vec::new();
            for _ in 0..30 {
                b.swap(b"warm", &mut got).unwrap();
            }
            b.recv(&mut got).unwrap();
            std::thread::sleep(delay);
            b.send(b"late").unwrap();
            b.flush().unwrap();
            b.linger(Duration::from_millis(30)).unwrap();
        });
        let mut got = Vec::new();
        for _ in 0..30 {
            a.swap(b"warm", &mut got).unwrap();
        }
        a.send(b"ask").unwrap();
        a.recv(&mut got).unwrap();
        assert_eq!(got, b"late");
        a.flush().unwrap();
        a.linger(Duration::from_millis(30)).unwrap();
        tb.join().unwrap();
        a.stats()
    }

    /// A node that computed past its timeout finds first the partner's own message, which was sent before the partner read ours and so acknowledges nothing; the acknowledgement waits behind it. Everything that has
    /// arrived is read before anything is sent again (PERF-267).
    #[test]
    fn an_acknowledgement_already_arrived_is_read_before_anything_is_sent_again() {
        let (mut a, mut b) = pair(CLEAN);
        a.send(b"ours").unwrap();
        b.send(b"sent before reading ours").unwrap();
        let mut got = Vec::new();
        b.recv(&mut got).unwrap();
        assert_eq!(got, b"ours");
        b.acknowledge().unwrap();
        std::thread::sleep(RTO_FIRST + Duration::from_millis(5));
        a.service().unwrap();
        assert_eq!((a.stats().retransmitted, a.unacknowledged()), (0, 0));
        a.recv(&mut got).unwrap();
        assert_eq!(got, b"sent before reading ours");
    }

    #[test]
    fn a_higher_minimum_timeout_retransmits_nothing_for_an_answer_that_is_only_late() {
        // The peer answers 8 ms late: nothing was lost, but the default timeout (300 microseconds once the exchange has warmed up) retransmits, a minimum of 200 ms does not.
        let default = a_late_answer(None, Duration::from_millis(8));
        assert!(default.retransmitted > 0, "{default:?}");
        let patient = a_late_answer(Some(Duration::from_millis(200)), Duration::from_millis(8));
        assert_eq!(patient.retransmitted, 0, "{patient:?}");
        assert_eq!(patient.delivered, 31);
    }

    #[test]
    fn a_lost_message_is_retransmitted_after_the_minimum_timeout_that_was_set() {
        // Everything is dropped for the first message: with a minimum of 40 ms it is retransmitted no sooner than that, and the exchange still completes exactly.
        let (mut a, mut b) = pair(CLEAN);
        a.set_rto_min(Duration::from_millis(40));
        let lost = a.seal(DATA, 0, b"lost once").unwrap();
        a.next_seq = 1;
        a.unacked.push_back(Unacked {
            seq: 0,
            datagram: lost,
            sent_at: Instant::now(),
            retransmitted: false,
        });
        let started = Instant::now();
        a.retransmit_at = Some(started + a.rto);
        assert!(a.rto >= Duration::from_millis(40));
        let tb = std::thread::spawn(move || {
            let mut got = Vec::new();
            b.recv(&mut got).unwrap();
            assert_eq!(got, b"lost once");
            b.flush().unwrap();
            b.linger(Duration::from_millis(60)).unwrap();
        });
        a.flush().unwrap();
        assert!(started.elapsed() >= Duration::from_millis(40));
        assert!(a.stats().retransmitted >= 1);
        tb.join().unwrap();
    }

    #[test]
    fn no_two_datagrams_are_sealed_under_the_same_nonce() {
        let (mut a, _b) = pair(CLEAN);
        // The same payload twice: under one nonce the CIPHERTEXTS (not the tags, which cover the header too) would be equal.
        a.send(&[0x5a; 200]).unwrap();
        a.send(&[0x5a; 200]).unwrap();
        let wire = &a.port.wire;
        let body = |d: &Vec<u8>| d[HEADER..d.len() - TAG].to_vec();
        assert_ne!(
            body(&wire[0]),
            body(&wire[1]),
            "two data messages, one nonce"
        );
        // The nonce of data n, of acknowledgement n and of the neighbours differ in every case.
        let all = [
            nonce(DATA, 0),
            nonce(DATA, 1),
            nonce(ACK, 0),
            nonce(ACK, 1),
            nonce(DATA, u64::MAX),
        ];
        for (i, x) in all.iter().enumerate() {
            for y in &all[i + 1..] {
                assert_ne!(x.as_ref(), y.as_ref());
            }
        }
    }

    #[test]
    fn the_keys_of_the_two_sides_match_crosswise_and_short_secrets_are_refused() {
        assert!(SessionKeys::from_secret(&[1; 15], Role::Initiator).is_err());
        let (mut a, mut b) = pair(CLEAN);
        // Both directions work, with the same secret and opposite roles.
        a.send(b"to the responder").unwrap();
        b.send(b"to the initiator").unwrap();
        let (mut x, mut y) = (Vec::new(), Vec::new());
        b.recv(&mut x).unwrap();
        a.recv(&mut y).unwrap();
        assert_eq!(
            (x.as_slice(), y.as_slice()),
            (&b"to the responder"[..], &b"to the initiator"[..])
        );
        // Two initiators cannot talk: the keys of the same role do not match.
        let (c, d) = pair(CLEAN);
        let mut same = UdpLink::new(
            d.port,
            SessionKeys::from_secret(&[7_u8; 32], Role::Initiator).unwrap(),
        );
        let mut first = c;
        first.send(b"x").unwrap();
        let datagram = first.port.wire[0].clone();
        same.scratch[..datagram.len()].copy_from_slice(&datagram);
        assert!(same.take(datagram.len()).is_none());
    }

    #[test]
    fn a_message_over_the_limit_is_refused_and_a_silent_peer_ends_in_a_timeout() {
        let (a, _b) = pair(CLEAN);
        let mut a = a.with_give_up(Duration::from_millis(60));
        assert!(a.send(&vec![0; MAX_PAYLOAD + 1]).is_err());
        a.send(&vec![0; MAX_PAYLOAD]).unwrap();
        // Nobody answers (the peer is alive but never reads): the wait ends with `TimedOut`, retransmitting meanwhile.
        let mut got = Vec::new();
        let error = a.recv(&mut got).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        assert!(a.stats().retransmitted > 0);
    }

    #[test]
    fn a_message_lost_on_a_link_the_node_is_not_waiting_on_is_retransmitted_while_it_waits_on_another()
     {
        // Node M has two peers, X and Y. M's message to X is lost; M then waits for Y's message, which depends on X having received M's message: only `recv_serving` (servicing X's link) gets out.
        let (mut m_x, mut x) = pair(CLEAN);
        let (mut m_y, mut y) = pair(Faults { seed: 2, ..CLEAN });
        // The loss, by hand: M seals the message to X and never puts it on the wire (as if lost) but keeps it as unacknowledged.
        let lost = m_x.seal(DATA, 0, b"to X, lost").unwrap();
        m_x.next_seq = 1;
        m_x.unacked.push_back(Unacked {
            seq: 0,
            datagram: lost,
            sent_at: Instant::now(),
            retransmitted: false,
        });
        m_x.retransmit_at = Some(Instant::now() + RTO_MIN);
        // Y answers M only after X has delivered M's message: the dependency that makes M's retransmission to X necessary.
        let (told, hears_x) = std::sync::mpsc::channel::<()>();
        let tx = std::thread::spawn(move || {
            let mut got = Vec::new();
            x.recv(&mut got).unwrap();
            assert_eq!(got, b"to X, lost");
            told.send(()).unwrap();
            x.flush().unwrap();
            x.linger(Duration::from_millis(50)).unwrap();
        });
        let ty = std::thread::spawn(move || {
            let mut got = Vec::new();
            y.recv(&mut got).unwrap();
            hears_x.recv().unwrap();
            y.send(b"from Y").unwrap();
            y.flush().unwrap();
        });
        m_y.send(b"to Y").unwrap();
        let mut got = Vec::new();
        // M waits on Y while servicing X: X's retransmission goes out, and Y's answer arrives.
        let mut serve = || m_x.service().map(|_| ());
        m_y.recv_serving(&mut got, &mut serve).unwrap();
        assert_eq!(got, b"from Y");
        assert!(m_x.stats().retransmitted > 0);
        m_y.flush().unwrap();
        m_x.flush().unwrap();
        tx.join().unwrap();
        ty.join().unwrap();
    }

    /// A node that waits for a message calls its `idle` work at the polls that found nothing, stops calling it when the message is there, and gets the message unchanged.
    #[test]
    fn the_idle_work_runs_while_the_peer_is_late_and_not_after() {
        let a = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let b = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        a.connect(b.local_addr().unwrap()).unwrap();
        b.connect(a.local_addr().unwrap()).unwrap();
        let secret = [43_u8; 32];
        let mut la = UdpLink::new(
            ConnectedUdp::new(a).unwrap(),
            SessionKeys::from_secret(&secret, Role::Initiator).unwrap(),
        );
        let mut lb = UdpLink::new(
            ConnectedUdp::new(b).unwrap(),
            SessionKeys::from_secret(&secret, Role::Responder).unwrap(),
        );
        let tb = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            lb.send(&[9_u8; 5_376]).unwrap();
            lb.flush().unwrap();
            lb.linger(Duration::from_millis(20)).unwrap();
        });
        let (mut idle_calls, mut got) = (0_u64, Vec::new());
        let started = Instant::now();
        la.recv_serving_idle(&mut got, &mut || Ok(()), &mut || idle_calls += 1)
            .unwrap();
        assert!(started.elapsed() >= Duration::from_millis(25));
        assert!(idle_calls > 10, "{idle_calls} idle calls in 30 ms");
        assert_eq!(got, vec![9_u8; 5_376]);
        la.flush().unwrap();
        tb.join().unwrap();
    }

    #[test]
    fn it_runs_over_real_udp_sockets_on_the_loopback() {
        let a = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let b = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        a.connect(b.local_addr().unwrap()).unwrap();
        b.connect(a.local_addr().unwrap()).unwrap();
        let secret = [42_u8; 32];
        let mut la = UdpLink::new(
            ConnectedUdp::new(a).unwrap(),
            SessionKeys::from_secret(&secret, Role::Initiator).unwrap(),
        );
        let mut lb = UdpLink::new(
            ConnectedUdp::new(b).unwrap(),
            SessionKeys::from_secret(&secret, Role::Responder).unwrap(),
        );
        let tb = std::thread::spawn(move || {
            let mut got = Vec::new();
            for k in 0..200_u32 {
                lb.swap(&vec![(k % 251) as u8; 10_752], &mut got).unwrap();
                assert_eq!(got, vec![(k % 7) as u8; 10_752]);
            }
            lb.flush().unwrap();
            lb.linger(Duration::from_millis(20)).unwrap();
        });
        let mut got = Vec::new();
        for k in 0..200_u32 {
            la.swap(&vec![(k % 7) as u8; 10_752], &mut got).unwrap();
            assert_eq!(got, vec![(k % 251) as u8; 10_752]);
        }
        la.flush().unwrap();
        la.linger(Duration::from_millis(20)).unwrap();
        tb.join().unwrap();
        assert_eq!(la.stats().rejected, 0);
    }

    /// A datagram's frames on an Ethernet: one frame with the IP, UDP and Ethernet overhead and the preamble and gap; above the MTU, fragments of a multiple of 8 bytes, each with its own overhead.
    #[test]
    fn a_datagram_costs_its_frames_on_the_wire() {
        // 1,377 bytes (a 1,344-byte payload sealed) + UDP 8 + IP 20 + 38 = 1,443: one frame, 11.5 microseconds at 1 Gbit/s
        assert_eq!(wire_bytes(1_377, 1500), (1_443, 1_443));
        assert_eq!(wire_nanos(1_443, 1000), 11_544);
        // the largest datagram that is one frame: 1,472 bytes of UDP payload, 1,538 on the wire
        assert_eq!(wire_bytes(1_472, 1500), (1_538, 1_538));
        // 5,000 bytes: IP payload 5,008 in fragments of 1,480, 1,480, 1,480 and 568
        assert_eq!(wire_bytes(5_000, 1500), (3 * 1_538 + 626, 626));
        // exactly two full fragments
        assert_eq!(wire_bytes(2_952, 1500), (2 * 1_538, 1_538));
        // a jumbo frame carries 5,378 bytes whole
        assert_eq!(wire_bytes(5_378, 9000), (5_378 + 28 + 38, 5_378 + 28 + 38));
        // the shortest frame is 84 bytes on the wire
        assert_eq!(wire_bytes(1, 1500).0, 84);
        assert!(LinkLimit::new(9, 1500, false).is_err());
        assert!(LinkLimit::new(1000, 500, false).is_err());
        assert!(LinkLimit::new(1000, 1500, false).is_ok());
    }

    /// The card sends one datagram after the other, idle time is not saved up, and the switch adds one frame time (of the last frame) to the delivery without holding the card.
    #[test]
    fn a_card_sends_one_datagram_after_the_other_and_a_switch_adds_one_frame() {
        let now = Instant::now();
        let card = LinkLimit::new(1000, 1500, false).unwrap();
        let first = card.schedule(now, 1_377);
        let second = card.schedule(now, 1_377);
        assert_eq!(first - now, Duration::from_nanos(11_544));
        assert_eq!(second - first, Duration::from_nanos(11_544));
        // an hour later the card is free: the datagram takes its own time only
        let later = now + Duration::from_secs(3600);
        assert_eq!(
            card.schedule(later, 1_377) - later,
            Duration::from_nanos(11_544)
        );
        // a clone is the same card: the links of a node share it
        let clone = card.clone();
        assert_eq!(
            clone.schedule(later, 1_377) - later,
            Duration::from_nanos(2 * 11_544)
        );
        // a message of four datagrams of 1,377 bytes, with a switch: 4 frames and then one more frame time
        let with_switch = LinkLimit::new(1000, 1500, true).unwrap();
        let mut last = now;
        for _ in 0..4 {
            last = with_switch.schedule(now, 1_377);
        }
        assert_eq!(last - now, Duration::from_nanos(5 * 11_544));
        // the switch's frame time is not the card's: the fifth frame starts when the fourth is out (4) and is delivered one frame time after it ends (5 + 1)
        assert_eq!(
            with_switch.schedule(now, 1_377) - now,
            Duration::from_nanos(6 * 11_544)
        );
    }

    /// A limited port holds a datagram back until the card would have sent it, loses none, and takes the whole queue's time to drain.
    #[test]
    fn a_limited_port_hands_datagrams_over_no_sooner_than_the_card_would() {
        let a = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let b = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        a.connect(b.local_addr().unwrap()).unwrap();
        b.connect(a.local_addr().unwrap()).unwrap();
        let (mut pa, mut pb) = (ConnectedUdp::new(a).unwrap(), ConnectedUdp::new(b).unwrap());
        assert!(pa.set_limit(Some(LinkLimit::new(100, 1500, false).unwrap())));
        // 10 datagrams of 1,200 bytes at 100 Mbit/s: 1,266 bytes on the wire each, 101.28 microseconds, 1.0128 ms in all
        let started = Instant::now();
        for k in 0..10_u8 {
            pa.send(&[k; 1_200]).unwrap();
        }
        let mut buf = vec![0_u8; 2_000];
        pa.drain().unwrap();
        assert!(
            started.elapsed() >= Duration::from_micros(1_012),
            "{:?}",
            started.elapsed()
        );
        let mut seen = Vec::new();
        let give_up = Instant::now() + Duration::from_secs(2);
        while seen.len() < 10 && Instant::now() < give_up {
            if let Some(n) = pb.try_recv(&mut buf).unwrap() {
                assert_eq!(n, 1_200);
                seen.push(buf[0]);
            }
        }
        assert_eq!(
            seen,
            (0..10).collect::<Vec<u8>>(),
            "every datagram, in order"
        );
        // taken off, a port sends at once and holds nothing back
        assert!(pa.set_limit(None));
        assert!(pa.pacing.is_none());
        pa.send(&[7; 1_200]).unwrap();
        let give_up = Instant::now() + Duration::from_secs(2);
        let mut arrived = None;
        while arrived.is_none() && Instant::now() < give_up {
            arrived = pb.try_recv(&mut buf).unwrap();
        }
        assert_eq!((arrived, buf[0]), (Some(1_200), 7));
    }

    /// Two links over limited ports exchange the same messages as without a limit, and a step takes at least the wire time of the datagrams of a message (4 of 1,344 bytes at 100 Mbit/s: 462 microseconds).
    #[test]
    fn a_limited_link_exchange_delivers_the_same_messages_and_takes_the_wire_time() {
        let a = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let b = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        a.connect(b.local_addr().unwrap()).unwrap();
        b.connect(a.local_addr().unwrap()).unwrap();
        let secret = [44_u8; 32];
        let mut la = UdpLink::new(
            ConnectedUdp::new(a).unwrap(),
            SessionKeys::from_secret(&secret, Role::Initiator).unwrap(),
        );
        let mut lb = UdpLink::new(
            ConnectedUdp::new(b).unwrap(),
            SessionKeys::from_secret(&secret, Role::Responder).unwrap(),
        );
        assert!(la.set_limit(Some(LinkLimit::new(100, 1500, false).unwrap())));
        assert!(lb.set_limit(Some(LinkLimit::new(100, 1500, false).unwrap())));
        const STEPS: u32 = 20;
        let step = |link: &mut UdpLink<ConnectedUdp>, mine: u8, theirs: u8| -> Duration {
            let mut got = Vec::new();
            let started = Instant::now();
            for k in 0..STEPS {
                for part in 0..4_u8 {
                    link.send(&[mine.wrapping_add(k as u8).wrapping_add(part); 1_344])
                        .unwrap();
                }
                for part in 0..4_u8 {
                    link.recv(&mut got).unwrap();
                    assert_eq!(
                        got,
                        vec![theirs.wrapping_add(k as u8).wrapping_add(part); 1_344]
                    );
                }
                link.drain().unwrap();
            }
            let took = started.elapsed();
            link.flush().unwrap();
            link.linger(Duration::from_millis(20)).unwrap();
            took
        };
        let tb = std::thread::spawn(move || step(&mut lb, 100, 1));
        let took = step(&mut la, 1, 100);
        let took_b = tb.join().unwrap();
        // the card's time alone is 20 x 461.8 microseconds
        assert!(
            took >= Duration::from_micros(9_200) && took_b >= Duration::from_micros(9_200),
            "{took:?} {took_b:?}"
        );
        assert_eq!(la.stats().rejected, 0);
    }
}
