//! Two pinned remote shards for the bounded real-model example.
use mesh_model::{RealCatalog, Result};
use mesh_peer::{
    Peer, Transport, quic::QuicTransport, session::SessionTransport, tls::TlsTransport,
};
use mesh_protocol::Advertisement;
use std::{
    net::SocketAddr,
    path::Path,
    time::{Duration, Instant},
};
pub struct Lane<'a> {
    peer: Peer,
    tls: &'a TlsTransport,
    persistent: SessionTransport<'a>,
    quic: Option<QuicTransport>,
    mode: &'a str,
    address: SocketAddr,
    ad: Advertisement,
    pub shard: u32,
    pub calls: usize,
    pub invocation_ms: f64,
}
impl<'a> Lane<'a> {
    pub fn open(
        catalog: &Path,
        tls: &'a TlsTransport,
        address: SocketAddr,
        mode: &'a str,
        shard: u32,
    ) -> Result<Self> {
        let catalog = RealCatalog::open(catalog, 33 * 1024 * 1024, 420 * 1024 * 1024)?;
        let expected: Vec<_> = catalog
            .expert_ids()
            .into_iter()
            .filter(|id| id % 4 == shard)
            .collect();
        if expected.is_empty() {
            return Err("empty remote shard inventory".into());
        }
        let local = catalog
            .expert_ids()
            .into_iter()
            .filter(|id| id % 2 == 1)
            .collect();
        let peer = Peer::with_real_experts(catalog, local, tls)?;
        let persistent = SessionTransport::new(Some(tls));
        let quic = if mode == "quic" {
            Some(QuicTransport::bind(
                super::lab_network::quic_bind(address),
                tls,
            )?)
        } else {
            None
        };
        let transport: &dyn Transport = match mode {
            "tls" => tls,
            "persistent" => &persistent,
            _ => quic.as_ref().ok_or("missing QUIC endpoint")?,
        };
        let found = peer.describe_with(transport, address, Duration::from_secs(10));
        let ad = match found {
            Ok(ad) => ad,
            Err(e) => {
                let _ = persistent.disconnect();
                if let Some(q) = &quic {
                    let _ = q.disconnect();
                }
                return Err(e.into());
            }
        };
        let own = peer.advertisement();
        if ad.experts != expected
            || ad.peer_id != tls.trusted_id()
            || ad.model_id != own.model_id
            || ad.input_size != own.input_size
            || ad.hidden_size != own.hidden_size
            || ad.total_experts != own.total_experts
            || ad.top_k != own.top_k
        {
            let _ = persistent.disconnect();
            if let Some(q) = &quic {
                let _ = q.disconnect();
            }
            return Err("remote model/shard inventory mismatch".into());
        }
        Ok(Self {
            peer,
            tls,
            persistent,
            quic,
            mode,
            address,
            ad,
            shard,
            calls: 0,
            invocation_ms: 0.,
        })
    }
    pub fn execute(&mut self, layer: usize, id: usize, input: &[f32]) -> Result<Vec<f32>> {
        if layer >= 16 || id >= 64 || id as u32 % 4 != self.shard {
            return Err("wrong remote shard coordinate".into());
        }
        let transport: &dyn Transport = match self.mode {
            "tls" => self.tls,
            "persistent" => &self.persistent,
            _ => self.quic.as_ref().ok_or("missing QUIC endpoint")?,
        };
        let clock = Instant::now();
        self.calls += 1;
        let result = self.peer.execute_advertised_expert_with(
            transport,
            self.address,
            input,
            Duration::from_secs(10),
            &self.ad,
            u32::try_from(layer * 64 + id)?,
        );
        self.invocation_ms += clock.elapsed().as_secs_f64() * 1000.;
        result.map_err(|error| {
            std::io::Error::new(
                error.kind(),
                format!(
                    "remote shard {} layer {layer} expert {id} call {} failed: {error}",
                    self.shard, self.calls
                ),
            )
            .into()
        })
    }
    pub fn transport_stats(&self) -> Result<serde_json::Value> {
        let stats = match self.mode {
            "persistent" => self.persistent.stats()?,
            "quic" => self.quic.as_ref().ok_or("missing QUIC endpoint")?.stats()?,
            _ => return Ok(serde_json::Value::Null),
        };
        Ok(
            serde_json::json!({"connections":stats.connections,"requests":stats.requests,"reused_requests":stats.reused_requests,"failures":stats.failures,"setup_us":stats.setup_us,"tcp_connect_us":stats.tcp_connect_us}),
        )
    }
    pub fn disconnect(&self) -> Result<()> {
        let first = self.persistent.disconnect();
        let second = self.quic.as_ref().map(|q| q.disconnect()).transpose();
        first?;
        second?;
        Ok(())
    }
}
