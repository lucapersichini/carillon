//! What the system counts of datagrams it did not deliver or hold back (PERF-259: where the datagrams of a stall are lost). Linux only: the UDP line of `/proc/net/snmp` (`udp.*`, the whole machine), the drops of this
//! program's own sockets in `/proc/net/udp` (`socket.drops`: mostly a full receive buffer), the kernel's backlog in `/proc/net/softnet_stat` (`softnet.*`), the errors and drops of every network interface but the loopback
//! (`IFACE.rx_dropped` ...) and, where `ethtool -S` runs and the card has them, the `*_allowance_exceeded` counters (cloud: packets queued OR dropped at the instance's network limits). A counter this system does not have is
//! ABSENT from a reading, never 0.
use std::collections::BTreeMap;

/// A reading: counter name to value since the system started (a difference: since the earlier reading).
pub type Counters = BTreeMap<String, u64>;

/// The `Udp:` lines of `/proc/net/snmp`: the names, then the values.
pub fn parse_snmp_udp(text: &str, into: &mut Counters) {
    let mut lines = text.lines().filter_map(|l| l.strip_prefix("Udp:"));
    let (Some(names), Some(values)) = (lines.next(), lines.next()) else {
        return;
    };
    for (name, value) in names.split_whitespace().zip(values.split_whitespace()) {
        if [
            "InDatagrams",
            "OutDatagrams",
            "NoPorts",
            "InErrors",
            "RcvbufErrors",
            "SndbufErrors",
            "InCsumErrors",
            "MemErrors",
        ]
        .contains(&name)
            && let Ok(value) = value.parse()
        {
            into.insert(format!("udp.{name}"), value);
        }
    }
}

/// The drops of the sockets bound to `ports`, summed, from `/proc/net/udp` (the local port in hexadecimal, the drops in the last column). Absent unless every port is found.
pub fn parse_udp_sockets(text: &str, ports: &[u16], into: &mut Counters) {
    let (mut found, mut drops) = (Vec::new(), 0);
    for line in text.lines().skip(1) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let Some(port) = fields
            .get(1)
            .and_then(|a| a.rsplit(':').next())
            .and_then(|p| u16::from_str_radix(p, 16).ok())
        else {
            continue;
        };
        if ports.contains(&port)
            && let Some(Ok(count)) = fields.last().map(|d| d.parse::<u64>())
        {
            found.push(port);
            drops += count;
        }
    }
    if !ports.is_empty() && ports.iter().all(|p| found.contains(p)) {
        into.insert("socket.drops".to_string(), drops);
    }
}

/// `/proc/net/softnet_stat`: a line a CPU, hexadecimal columns; the second is the datagrams dropped for a full backlog, the third how often the kernel ran out of time to empty it.
pub fn parse_softnet(text: &str, into: &mut Counters) {
    for (column, name) in [(1, "softnet.dropped"), (2, "softnet.time_squeeze")] {
        let values: Vec<u64> = text
            .lines()
            .filter_map(|l| l.split_whitespace().nth(column))
            .filter_map(|v| u64::from_str_radix(v, 16).ok())
            .collect();
        if !values.is_empty() {
            into.insert(name.to_string(), values.iter().sum());
        }
    }
}

/// The `*_allowance_exceeded` lines of `ethtool -S IFACE` (`name: value`).
pub fn parse_ethtool(text: &str, interface: &str, into: &mut Counters) {
    for line in text.lines() {
        if let Some((name, value)) = line.split_once(':')
            && name.trim().ends_with("_allowance_exceeded")
            && let Ok(value) = value.trim().parse()
        {
            into.insert(format!("{interface}.{}", name.trim()), value);
        }
    }
}

/// A reading now; `ports` are the program's own. It reads a few files and runs `ethtool` once an interface: milliseconds, so keep it outside what is timed.
pub fn read(ports: &[u16]) -> Counters {
    let mut counters = Counters::new();
    if !cfg!(target_os = "linux") {
        return counters;
    }
    let text = |path: &str| std::fs::read_to_string(path).unwrap_or_default();
    parse_snmp_udp(&text("/proc/net/snmp"), &mut counters);
    parse_udp_sockets(&text("/proc/net/udp"), ports, &mut counters);
    parse_softnet(&text("/proc/net/softnet_stat"), &mut counters);
    for entry in std::fs::read_dir("/sys/class/net")
        .into_iter()
        .flatten()
        .flatten()
    {
        let interface = entry.file_name().to_string_lossy().into_owned();
        if interface == "lo" {
            continue;
        }
        for name in [
            "rx_dropped",
            "rx_missed_errors",
            "rx_errors",
            "tx_dropped",
            "tx_errors",
        ] {
            if let Ok(value) = text(&format!("/sys/class/net/{interface}/statistics/{name}"))
                .trim()
                .parse()
            {
                counters.insert(format!("{interface}.{name}"), value);
            }
        }
        if let Ok(out) = std::process::Command::new("ethtool")
            .arg("-S")
            .arg(&interface)
            .output()
            && out.status.success()
        {
            parse_ethtool(
                &String::from_utf8_lossy(&out.stdout),
                &interface,
                &mut counters,
            );
        }
    }
    counters
}

/// What was counted between two readings: the counters both have (one that went down counts 0).
pub fn between(before: &Counters, after: &Counters) -> Counters {
    after
        .iter()
        .filter_map(|(name, value)| {
            before
                .get(name)
                .map(|earlier| (name.clone(), value.saturating_sub(*earlier)))
        })
        .collect()
}

/// The counters of a difference that say something was lost or held back: not zero, and not the plain traffic or the backlog's time limit.
pub fn losses(counted: &Counters) -> Vec<(&str, u64)> {
    counted
        .iter()
        .filter(|(name, value)| {
            **value > 0
                && ![
                    "udp.InDatagrams",
                    "udp.OutDatagrams",
                    "softnet.time_squeeze",
                ]
                .contains(&name.as_str())
        })
        .map(|(name, value)| (name.as_str(), *value))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SNMP: &str = "Ip: Forwarding DefaultTTL\nIp: 1 64\nUdp: InDatagrams NoPorts InErrors OutDatagrams RcvbufErrors SndbufErrors InCsumErrors IgnoredMulti MemErrors\nUdp: 1000 2 30 900 28 0 1 5 0\nUdpLite: InDatagrams\nUdpLite: 7\n";
    // port 47000 is B798 in hexadecimal, 47001 B799
    const SOCKETS: &str = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode ref pointer drops\n 12: 00000000:B798 0100007F:B7A0 01 00000000:00000000 00:00000000 00000000     0        0 1 2 0000000000000000 17\n 13: 00000000:B799 0100007F:B7A1 01 00000000:00000000 00:00000000 00000000     0        0 3 2 0000000000000000 4\n 14: 00000000:0044 00000000:0000 07 00000000:00000000 00:00000000 00000000     0        0 4 2 0000000000000000 99\n";

    #[test]
    fn the_systems_counters_are_read_and_a_missing_one_is_absent() {
        let mut c = Counters::new();
        parse_snmp_udp(SNMP, &mut c);
        assert_eq!(
            (
                c["udp.RcvbufErrors"],
                c["udp.InErrors"],
                c["udp.InDatagrams"]
            ),
            (28, 30, 1000)
        );
        assert!(!c.contains_key("udp.IgnoredMulti"));
        parse_udp_sockets(SOCKETS, &[47000, 47001], &mut c);
        assert_eq!(c["socket.drops"], 21);
        let mut missing = Counters::new();
        parse_udp_sockets(SOCKETS, &[47000, 47002], &mut missing);
        parse_snmp_udp("", &mut missing);
        parse_softnet("", &mut missing);
        assert!(missing.is_empty());
        parse_softnet(
            "0000a 00000002 00000001 0\n0000b 00000010 00000000 0\n",
            &mut c,
        );
        assert_eq!((c["softnet.dropped"], c["softnet.time_squeeze"]), (18, 1));
        parse_ethtool(
            "NIC statistics:\n     tx_timeout: 3\n     pps_allowance_exceeded: 250\n     bw_in_allowance_exceeded: 0\n     conntrack_allowance_available: 5000\n",
            "ens5",
            &mut c,
        );
        assert_eq!(
            (
                c["ens5.pps_allowance_exceeded"],
                c["ens5.bw_in_allowance_exceeded"]
            ),
            (250, 0)
        );
        assert!(
            !c.contains_key("ens5.tx_timeout")
                && !c.contains_key("ens5.conntrack_allowance_available")
        );
    }

    #[test]
    fn a_difference_keeps_the_zeros_and_names_the_losses() {
        let reading = |pairs: &[(&str, u64)]| {
            pairs
                .iter()
                .map(|(n, v)| (n.to_string(), *v))
                .collect::<Counters>()
        };
        let before = reading(&[
            ("udp.InDatagrams", 10),
            ("udp.RcvbufErrors", 5),
            ("socket.drops", 7),
            ("ens5.rx_dropped", 9),
        ]);
        let after = reading(&[
            ("udp.InDatagrams", 110),
            ("udp.RcvbufErrors", 8),
            ("socket.drops", 7),
            ("ens5.rx_dropped", 2),
            ("new.rx_errors", 4),
        ]);
        let counted = between(&before, &after);
        assert_eq!(
            counted,
            reading(&[
                ("udp.InDatagrams", 100),
                ("udp.RcvbufErrors", 3),
                ("socket.drops", 0),
                ("ens5.rx_dropped", 0)
            ])
        );
        assert_eq!(losses(&counted), vec![("udp.RcvbufErrors", 3)]);
    }
}
