use libp2p::{
    Multiaddr, PeerId,
    core::{
        Transport,
        transport::{DialOpts, ListenerId, TransportError, TransportEvent},
    },
    multiaddr::Protocol,
};
use std::{
    pin::Pin,
    task::{Context, Poll},
};
/// A literal loopback TCP address, optionally ending in exactly one PeerId.
pub fn allowed(address: &Multiaddr, listen: bool) -> bool {
    if address.len() > 256 {
        return false;
    }
    let mut parts = address.iter();
    match parts.next() {
        Some(Protocol::Ip4(ip)) if ip.is_loopback() => {}
        Some(Protocol::Ip6(ip)) if ip.is_loopback() => {}
        _ => return false,
    }
    match parts.next() {
        Some(Protocol::Tcp(port)) if listen || port != 0 => {}
        _ => return false,
    }
    match parts.next() {
        None => true,
        Some(Protocol::P2p(_)) => parts.next().is_none(),
        _ => false,
    }
}
pub fn bootstrap(address: &Multiaddr) -> std::io::Result<(PeerId, Multiaddr)> {
    if !allowed(address, false) {
        return Err(super::invalid(
            "only literal loopback TCP discovery addresses are allowed",
        ));
    }
    let mut base = address.clone();
    match base.pop() {
        Some(Protocol::P2p(peer)) => Ok((peer, base)),
        _ => Err(super::invalid("bootstrap requires /p2p/PeerId")),
    }
}
/// Enforces policy at every dial, including addresses learned through Kademlia.
pub struct Loopback<T>(pub T);
impl<T: Transport + Unpin> Transport for Loopback<T> {
    type Output = T::Output;
    type Error = T::Error;
    type ListenerUpgrade = T::ListenerUpgrade;
    type Dial = T::Dial;
    fn listen_on(
        &mut self,
        id: ListenerId,
        address: Multiaddr,
    ) -> Result<(), TransportError<Self::Error>> {
        if !allowed(&address, true) {
            return Err(TransportError::MultiaddrNotSupported(address));
        }
        self.0.listen_on(id, address)
    }
    fn remove_listener(&mut self, id: ListenerId) -> bool {
        self.0.remove_listener(id)
    }
    fn dial(
        &mut self,
        address: Multiaddr,
        opts: DialOpts,
    ) -> Result<Self::Dial, TransportError<Self::Error>> {
        if !allowed(&address, false) {
            return Err(TransportError::MultiaddrNotSupported(address));
        }
        self.0.dial(address, opts)
    }
    fn poll(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<TransportEvent<Self::ListenerUpgrade, Self::Error>> {
        Pin::new(&mut self.get_mut().0).poll(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_loopback_tcp_and_port_policy() {
        for value in [
            "/ip4/127.0.0.1/tcp/9",
            "/ip4/127.23.4.5/tcp/9",
            "/ip6/::1/tcp/9",
        ] {
            let address = value.parse().unwrap();
            assert!(allowed(&address, false));
            assert!(allowed(&address, true));
        }
        let ephemeral = "/ip4/127.0.0.1/tcp/0".parse().unwrap();
        assert!(allowed(&ephemeral, true));
        assert!(!allowed(&ephemeral, false));
    }

    #[test]
    fn dns_nonloopback_wildcard_and_extra_protocols_are_rejected() {
        for value in [
            "/ip4/0.0.0.0/tcp/9",
            "/ip4/192.0.2.1/tcp/9",
            "/ip6/::/tcp/9",
            "/ip6/2001:db8::1/tcp/9",
            "/dns/localhost/tcp/9",
            "/ip4/127.0.0.1/udp/9/quic-v1",
            "/ip4/127.0.0.1/tcp/9/ws",
            "/ip4/127.0.0.1/tcp/9/p2p-circuit",
            "/ip4/127.0.0.1",
        ] {
            let address = value.parse().unwrap();
            assert!(!allowed(&address, false), "accepted {value}");
            assert!(!allowed(&address, true), "accepted listener {value}");
            assert!(bootstrap(&address).is_err());
        }
    }

    #[test]
    fn bootstrap_requires_single_terminal_peer_and_preserves_base() {
        let peer = libp2p::identity::Keypair::generate_ed25519()
            .public()
            .to_peer_id();
        let base: Multiaddr = "/ip4/127.0.0.1/tcp/1234".parse().unwrap();
        assert!(bootstrap(&base).is_err());
        let address = base.clone().with(Protocol::P2p(peer));
        assert_eq!(bootstrap(&address).unwrap(), (peer, base));
        let duplicate = address.clone().with(Protocol::P2p(peer));
        assert!(!allowed(&duplicate, false));
        assert!(bootstrap(&duplicate).is_err());
        let trailing = address.with(Protocol::Tcp(1235));
        assert!(!allowed(&trailing, false));
        assert!(bootstrap(&trailing).is_err());
    }
}
