//! Explicit network scope for authenticated development examples only.
use mesh_model::Result;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

pub fn arguments(mut args: Vec<String>) -> (Vec<String>, bool) {
    let enabled = args.last().is_some_and(|a| a == "--private-lab");
    if enabled {
        args.pop();
    }
    (args, enabled)
}

pub fn endpoint(address: &str, private_lab: bool) -> Result<SocketAddr> {
    let address: SocketAddr = address.parse()?;
    let allowed = address.ip().is_loopback()
        || (private_lab && matches!(address.ip(), IpAddr::V4(ip) if ip.is_private()));
    if !allowed || address.port() == 0 {
        return Err("explicit loopback or opted-in private IPv4 endpoint required".into());
    }
    Ok(address)
}

pub fn quic_bind(remote: SocketAddr) -> SocketAddr {
    let bind = match remote.ip() {
        IpAddr::V6(_) => IpAddr::V6(Ipv6Addr::LOCALHOST),
        IpAddr::V4(ip) if ip.is_loopback() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V4(_) => IpAddr::V4(Ipv4Addr::UNSPECIFIED),
    };
    SocketAddr::new(bind, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_private_scope_rejects_public_wildcard_and_link_local() {
        assert!(endpoint("127.0.0.1:17881", false).is_ok());
        for value in ["10.0.0.2:17881", "172.16.0.2:17881", "192.168.1.2:17881"] {
            assert!(endpoint(value, false).is_err());
            assert!(endpoint(value, true).is_ok());
        }
        for value in [
            "0.0.0.0:17881",
            "8.8.8.8:17881",
            "169.254.1.2:17881",
            "[::]:17881",
            "10.0.0.2:0",
        ] {
            assert!(endpoint(value, true).is_err());
        }
    }

    #[test]
    fn opt_in_is_trailing_and_quic_selects_routable_socket() {
        let (args, enabled) = arguments(vec!["serve".into(), "--private-lab".into()]);
        assert!(enabled);
        assert_eq!(args, ["serve"]);
        assert!(!arguments(vec!["serve".into()]).1);
        assert_eq!(
            quic_bind(endpoint("[::1]:1", false).unwrap()).ip(),
            IpAddr::V6(Ipv6Addr::LOCALHOST)
        );
        assert!(
            quic_bind(endpoint("127.0.0.1:1", false).unwrap())
                .ip()
                .is_loopback()
        );
        assert!(
            quic_bind(endpoint("10.0.0.2:1", true).unwrap())
                .ip()
                .is_unspecified()
        );
    }
}
