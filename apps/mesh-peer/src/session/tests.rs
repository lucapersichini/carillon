use super::*;
use crate::Peer;
use mesh_engine::Config;
use std::net::TcpListener;
fn peer() -> Peer {
    Peer::new(Config {
        experts: 4,
        input_size: 8,
        hidden_size: 16,
        ..Config::default()
    })
    .unwrap()
}
fn accept(listener: &TcpListener) -> TcpStream {
    listener.set_nonblocking(true).unwrap();
    let start = Instant::now();
    loop {
        match listener.accept() {
            Ok((s, _)) => {
                s.set_nonblocking(false).unwrap();
                s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                s.set_write_timeout(Some(Duration::from_secs(2))).unwrap();
                return s;
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                assert!(start.elapsed() < Duration::from_secs(2));
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => panic!("{e}"),
        }
    }
}
#[test]
fn reuse_resets_each_operation_deadline() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        peer()
            .serve_persistent(listener, 1, Duration::from_millis(500))
            .unwrap()
    });
    let transport = SessionTransport::new(None);
    let mut first_setup = None;
    for id in [1, 2] {
        assert_eq!(
            transport
                .invoke(
                    address,
                    &Message::Ping { request_id: id },
                    Duration::from_millis(100)
                )
                .unwrap(),
            Message::Pong { request_id: id }
        );
        if id == 1 {
            first_setup = Some(transport.stats().unwrap().setup_us);
            transport
                .state
                .lock()
                .unwrap()
                .connection
                .as_mut()
                .unwrap()
                .stream
                .deadline(Instant::now() - Duration::from_secs(1));
        }
    }
    let stats = transport.stats().unwrap();
    assert_eq!(Some(stats.setup_us), first_setup);
    assert!(stats.tcp_connect_us.unwrap() > 0.0);
    assert!(stats.setup_us >= stats.tcp_connect_us.unwrap());
    assert_eq!(
        (stats.connections, stats.requests, stats.reused_requests),
        (1, 2, 1)
    );
    transport.disconnect().unwrap();
    server.join().unwrap();
}
#[test]
fn expired_connection_is_replaced_without_replaying() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        peer()
            .serve_persistent(listener, 2, Duration::from_secs(1))
            .unwrap()
    });
    let transport = SessionTransport::new(None);
    transport
        .invoke(
            address,
            &Message::Ping { request_id: 1 },
            Duration::from_secs(1),
        )
        .unwrap();
    transport
        .state
        .lock()
        .unwrap()
        .connection
        .as_mut()
        .unwrap()
        .created = Instant::now() - MAX_SESSION_AGE;
    transport
        .invoke(
            address,
            &Message::Ping { request_id: 2 },
            Duration::from_secs(1),
        )
        .unwrap();
    assert_eq!(transport.stats().unwrap().connections, 2);
    transport.disconnect().unwrap();
    server.join().unwrap();
}
#[test]
fn correlation_error_drops_connection_and_next_explicit_request_reconnects() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let mut first = accept(&listener);
        assert_eq!(read_message(&mut first).unwrap().request_id(), 1);
        write_message(&mut first, &Message::Pong { request_id: 999 }).unwrap();
        drop(first);
        let mut second = accept(&listener);
        assert_eq!(read_message(&mut second).unwrap().request_id(), 2);
        write_message(&mut second, &Message::Pong { request_id: 2 }).unwrap();
    });
    let transport = SessionTransport::new(None);
    assert!(
        transport
            .invoke(
                address,
                &Message::Ping { request_id: 1 },
                Duration::from_secs(1)
            )
            .is_err()
    );
    let stats = transport.stats().unwrap();
    assert_eq!(
        (stats.requests, stats.failures, stats.connections),
        (1, 1, 1)
    );
    assert!(transport.state.lock().unwrap().connection.is_none());
    transport
        .invoke(
            address,
            &Message::Ping { request_id: 2 },
            Duration::from_secs(1),
        )
        .unwrap();
    assert_eq!(transport.stats().unwrap().connections, 2);
    server.join().unwrap();
}
#[test]
fn reused_connection_timeout_discards_stream() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let mut socket = accept(&listener);
        let first = read_message(&mut socket).unwrap();
        write_message(
            &mut socket,
            &Message::Pong {
                request_id: first.request_id(),
            },
        )
        .unwrap();
        read_message(&mut socket).unwrap();
        std::thread::sleep(Duration::from_millis(250));
    });
    let transport = SessionTransport::new(None);
    transport
        .invoke(
            address,
            &Message::Ping { request_id: 1 },
            Duration::from_secs(1),
        )
        .unwrap();
    let start = Instant::now();
    assert!(
        transport
            .invoke(
                address,
                &Message::Ping { request_id: 2 },
                Duration::from_millis(40)
            )
            .is_err()
    );
    assert!(start.elapsed() < Duration::from_secs(1));
    let stats = transport.stats().unwrap();
    assert_eq!(
        (stats.connections, stats.reused_requests, stats.failures),
        (1, 1, 1)
    );
    assert!(transport.state.lock().unwrap().connection.is_none());
    server.join().unwrap();
}
#[test]
fn malformed_reused_reply_discards_stream() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let mut socket = accept(&listener);
        let first = read_message(&mut socket).unwrap();
        write_message(
            &mut socket,
            &Message::Pong {
                request_id: first.request_id(),
            },
        )
        .unwrap();
        read_message(&mut socket).unwrap();
        socket.write_all(&u32::MAX.to_be_bytes()).unwrap();
    });
    let transport = SessionTransport::new(None);
    transport
        .invoke(
            address,
            &Message::Ping { request_id: 1 },
            Duration::from_secs(1),
        )
        .unwrap();
    assert!(
        transport
            .invoke(
                address,
                &Message::Ping { request_id: 2 },
                Duration::from_secs(1)
            )
            .is_err()
    );
    assert!(transport.state.lock().unwrap().connection.is_none());
    server.join().unwrap();
}
#[test]
fn concurrency_is_rejected_without_waiting_and_plaintext_stays_local() {
    let transport = SessionTransport::new(None);
    let guard = transport.state.lock().unwrap();
    assert_eq!(
        transport
            .invoke(
                "127.0.0.1:1".parse().unwrap(),
                &Message::Ping { request_id: 1 },
                Duration::from_secs(1)
            )
            .unwrap_err()
            .kind(),
        io::ErrorKind::WouldBlock
    );
    drop(guard);
    assert_eq!(transport.stats().unwrap().requests, 0);
    assert_eq!(
        transport
            .invoke(
                "192.0.2.1:1".parse().unwrap(),
                &Message::Ping { request_id: 2 },
                Duration::from_secs(1)
            )
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied
    );
}
#[test]
fn shorter_server_idle_timeout_fails_once_without_replay_then_recovers() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        peer()
            .serve_persistent(listener, 2, Duration::from_millis(50))
            .unwrap()
    });
    let transport = SessionTransport::new(None);
    transport
        .invoke(
            address,
            &Message::Ping { request_id: 1 },
            Duration::from_secs(1),
        )
        .unwrap();
    std::thread::sleep(Duration::from_millis(150));
    assert!(
        transport
            .invoke(
                address,
                &Message::Ping { request_id: 2 },
                Duration::from_secs(1)
            )
            .is_err()
    );
    assert_eq!(
        (
            transport.stats().unwrap().connections,
            transport.stats().unwrap().failures
        ),
        (1, 1)
    );
    transport
        .invoke(
            address,
            &Message::Ping { request_id: 3 },
            Duration::from_secs(1),
        )
        .unwrap();
    assert_eq!(transport.stats().unwrap().connections, 2);
    transport.disconnect().unwrap();
    server.join().unwrap();
}

#[test]
fn near_expiry_reconnects_before_sending_a_new_request() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let mut first = accept(&listener);
        assert_eq!(read_message(&mut first).unwrap().request_id(), 1);
        write_message(&mut first, &Message::Pong { request_id: 1 }).unwrap();
        let mut scratch = Vec::new();
        assert!(
            read_next_message_buffered(&mut first, &mut scratch)
                .unwrap()
                .is_none()
        );
        drop(first);
        let mut second = accept(&listener);
        assert_eq!(read_message(&mut second).unwrap().request_id(), 2);
        write_message(&mut second, &Message::Pong { request_id: 2 }).unwrap();
    });
    let transport = SessionTransport::new(None);
    transport
        .invoke(
            address,
            &Message::Ping { request_id: 1 },
            Duration::from_secs(1),
        )
        .unwrap();
    transport
        .state
        .lock()
        .unwrap()
        .connection
        .as_mut()
        .unwrap()
        .created = Instant::now() - MAX_SESSION_AGE + Duration::from_millis(100);
    let response = transport.invoke(
        address,
        &Message::Ping { request_id: 2 },
        Duration::from_secs(1),
    );
    transport.disconnect().unwrap();
    let joined = server.join();
    assert_eq!(response.unwrap(), Message::Pong { request_id: 2 });
    joined.unwrap();
    let stats = transport.stats().unwrap();
    assert_eq!(
        (
            stats.connections,
            stats.requests,
            stats.reused_requests,
            stats.failures
        ),
        (2, 2, 0, 0)
    );
}

fn ping(id: u64) -> Message {
    Message::Ping { request_id: id }
}
#[test]
fn pipelined_operation_keeps_two_requests_in_flight_and_preserves_order() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let mut stream = accept(&listener);
        // The second request must arrive before the first reply is written: a client that waited
        // for each reply would make this read time out.
        let first = read_message(&mut stream).unwrap();
        let second = read_message(&mut stream).unwrap();
        for request in [&first, &second] {
            let reply = Message::Pong {
                request_id: request.request_id(),
            };
            write_message(&mut stream, &reply).unwrap();
        }
        let third = read_message(&mut stream).unwrap();
        let reply = Message::Pong {
            request_id: third.request_id(),
        };
        write_message(&mut stream, &reply).unwrap();
    });
    let transport = SessionTransport::new(None);
    let replies = transport
        .invoke_many(
            address,
            &[ping(1), ping(2), ping(3)],
            Duration::from_secs(2),
        )
        .unwrap();
    assert_eq!(
        replies,
        [
            Message::Pong { request_id: 1 },
            Message::Pong { request_id: 2 },
            Message::Pong { request_id: 3 }
        ]
    );
    let stats = transport.stats().unwrap();
    assert_eq!(
        (
            stats.connections,
            stats.requests,
            stats.reused_requests,
            stats.failures
        ),
        (1, 3, 2, 0)
    );
    transport.disconnect().unwrap();
    server.join().unwrap();
}
#[test]
fn pipelined_operation_matches_sequential_requests_on_a_real_peer_and_reuses_the_connection() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        peer()
            .serve_persistent(listener, 1, Duration::from_secs(2))
            .unwrap()
    });
    let transport = SessionTransport::new(None);
    let messages: Vec<_> = (1..=5).map(ping).collect();
    let timeout = Duration::from_secs(2);
    let many = transport.invoke_many(address, &messages, timeout).unwrap();
    let single: Vec<_> = (6..=10)
        .map(|id| transport.invoke(address, &ping(id), timeout).unwrap())
        .collect();
    assert_eq!(many.len(), 5);
    for (reply, id) in many.iter().zip(1..) {
        assert_eq!(reply, &Message::Pong { request_id: id });
    }
    for (reply, id) in single.iter().zip(6..) {
        assert_eq!(reply, &Message::Pong { request_id: id });
    }
    let stats = transport.stats().unwrap();
    assert_eq!(
        (stats.connections, stats.requests, stats.reused_requests),
        (1, 10, 9)
    );
    transport.disconnect().unwrap();
    server.join().unwrap();
}
#[test]
fn pipelined_correlation_error_discards_the_connection_and_fails_the_whole_operation() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let mut stream = accept(&listener);
        let first = read_message(&mut stream).unwrap();
        let _second = read_message(&mut stream).unwrap();
        let reply = Message::Pong {
            request_id: first.request_id(),
        };
        write_message(&mut stream, &reply).unwrap();
        // Wrong correlation ID for the second reply.
        write_message(&mut stream, &Message::Pong { request_id: 99 }).unwrap();
    });
    let transport = SessionTransport::new(None);
    let result = transport.invoke_many(address, &[ping(1), ping(2)], Duration::from_secs(2));
    assert!(result.is_err());
    let stats = transport.stats().unwrap();
    assert_eq!((stats.connections, stats.failures), (1, 1));
    assert!(transport.state.lock().unwrap().connection.is_none());
    server.join().unwrap();
}
#[test]
fn operation_size_is_bounded_and_a_connection_without_room_is_replaced() {
    let transport = SessionTransport::new(None);
    let address: SocketAddr = "127.0.0.1:1".parse().unwrap();
    assert!(
        transport
            .invoke_many(address, &[], Duration::from_secs(1))
            .is_err()
    );
    let too_many: Vec<_> = (0..=MAX_SESSION_REQUESTS as u64).map(ping).collect();
    assert!(
        transport
            .invoke_many(address, &too_many, Duration::from_secs(1))
            .is_err()
    );
    assert!(
        transport
            .invoke_many(address, &[ping(1)], Duration::ZERO)
            .is_err()
    );
    // Rejected before any state change: nothing was counted.
    assert_eq!(transport.stats().unwrap().requests, 0);
}
