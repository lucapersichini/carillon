# Bounded persistent peer sessions

Opt-in `--persistent` on both peers reuses one sequential TCP connection, with optional mutual TLS. The default one-request mode remains available. There is no multiplexing, connection pool or background retry. `SessionTransport` implements the existing Transport interface, so cached/in-memory models and static placement do not depend on connection lifecycle.

One transport owns at most one connection to one address. Calls use try_lock: concurrent invocations return WouldBlock rather than forming an application queue. A changed address, 256 completed requests, 60 seconds from connection initiation or the prior operation's deadline expires client reuse before sending the next explicit request. Establishing a new connection before an unsent request is not replay. Each response must match its request ID. Errors discard the stream, and the failed request is never automatically repeated; later explicit calls may establish a fresh connection.

The server accepts at most its configured number of connections. Each persistent connection handles at most 256 frames, with a 60-second lifetime cap beginning at the application session (TLS authentication has its own operation deadline). Each subsequent request gets a fresh frame/response deadline capped by session lifetime. A trickle within one frame does not reset it. Clean EOF between frames ends a session; EOF inside a prefix/body is an error. All existing frame/tensor bounds apply. CPU/storage work is synchronous and not preempted by network deadlines.

Server idle time is limited by its request timeout (2 seconds in CLI). Client reuse expiry is conservative relative to its previous operation budget; it is not a guarantee that the server remains connected. If the server has a shorter idle limit, restarts or closes unexpectedly, the next request may fail; it is not replayed. Matching limits and a future explicit session negotiation would improve this. Sequential serving means a persistent connection occupies the service until EOF, timeout or limits; fair concurrent serving is future work.

TLS still uses 1.3, mutual certificate validation, exact leaf pinning and ALPN mesh-moe/2 before any application bytes. Reuse does not enable 0-RTT or resumption. A live connection retains its handshake identity until bounded expiry; certificate rotation/revocation is not checked on every frame. Advertisement identity must still match the pinned peer. The v2 frame format is unchanged, but persistence requires both ends to opt in; there is no automatic downgrade after a failed request.

CLI example:

```sh
mesh-peer serve 127.0.0.1:7777 1 even --cache-dir ./store-b --cache-budget-mib 17 --persistent
mesh-peer run-distributed 127.0.0.1:7777 --cache-dir ./store-a --cache-budget-mib 17 --persistent --iterations 20
```

Add the existing --tls-cert/--tls-key/--trust-cert flags to both for authenticated deployment. The server's connection count is independent of frame count. One 20-iteration inference workload uses 40 frames with one remote expert or 60 with two, fitting one session. `run-distributed` includes session counters: successfully established connections, admitted invoke attempts, reused-stream attempts and failed attempts. A protocol Failure response counts as a completed transport exchange. Invalid timeout and busy-admission rejection precede those counters. Default mode emits session:null.

Tests cover reused deadlines, explicit reconnect after correlation failure, malformed replies, timeout, expiry, concurrent-call rejection, shorter server idle recovery without retry, EOF framing, authenticated partial stores and request-limit rollover (260 frames across two connections). Untrusted TLS is rejected before any expert file read. See ../benchmarks/persistent-sessions.md for executed measurements and research/transport-discovery-and-fusion.md for the next transport/discovery/backend evaluation.
