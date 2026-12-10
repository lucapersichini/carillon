//! Fixed-placement expert bridge for the session-service laboratory.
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

pub struct Remote<'a> {
    peer: Peer,
    tls: &'a TlsTransport,
    persistent: SessionTransport<'a>,
    quic: Option<QuicTransport>,
    mode: String,
    address: SocketAddr,
    advertisement: Option<Advertisement>,
    pub calls: usize,
    pub invocation_ms: f64,
}
impl<'a> Remote<'a> {
    pub fn open(
        catalog: &Path,
        tls: &'a TlsTransport,
        address: &str,
        mode: &str,
        private_lab: bool,
    ) -> Result<Self> {
        if !matches!(mode, "tls" | "persistent" | "quic") {
            return Err("expert transport must be tls, persistent or quic".into());
        }
        let address = super::lab_network::endpoint(address, private_lab)?;
        let catalog = RealCatalog::open(catalog, 33 * 1024 * 1024, 420 * 1024 * 1024)?;
        let ids = catalog
            .expert_ids()
            .into_iter()
            .filter(|id| !id.is_multiple_of(2))
            .collect();
        let peer = Peer::with_real_experts(catalog, ids, tls)?;
        let persistent = SessionTransport::new(Some(tls));
        let quic = if mode == "quic" {
            Some(QuicTransport::bind(
                super::lab_network::quic_bind(address),
                tls,
            )?)
        } else {
            None
        };
        Ok(Self {
            peer,
            tls,
            persistent,
            quic,
            mode: mode.into(),
            address,
            advertisement: None,
            calls: 0,
            invocation_ms: 0.,
        })
    }
    pub fn execute(&mut self, layer: usize, id: usize, input: &[f32]) -> Result<Option<Vec<f32>>> {
        if layer >= 16 || id >= 64 {
            return Err("expert coordinate out of bounds".into());
        }
        if !id.is_multiple_of(2) {
            return Ok(None);
        }
        let flat = u32::try_from(layer * 64 + id)?;
        let transport: &dyn Transport = match self.mode.as_str() {
            "tls" => self.tls,
            "persistent" => &self.persistent,
            _ => self.quic.as_ref().ok_or("missing QUIC endpoint")?,
        };
        let start = Instant::now();
        if self.advertisement.is_none() {
            let advertisement =
                self.peer
                    .describe_with(transport, self.address, Duration::from_secs(10))?;
            if advertisement.experts.is_empty()
                || advertisement.experts.iter().any(|id| !id.is_multiple_of(2))
            {
                return Err("unexpected remote expert inventory".into());
            }
            self.advertisement = Some(advertisement);
        }
        let result = self.peer.execute_advertised_expert_with(
            transport,
            self.address,
            input,
            Duration::from_secs(10),
            self.advertisement.as_ref().ok_or("missing advertisement")?,
            flat,
        );
        self.invocation_ms += start.elapsed().as_secs_f64() * 1000.;
        self.calls += 1;
        Ok(Some(result?))
    }
    pub fn transport_stats(&self) -> Result<serde_json::Value> {
        let stats = match self.mode.as_str() {
            "persistent" => self.persistent.stats()?,
            "quic" => self.quic.as_ref().ok_or("missing QUIC endpoint")?.stats()?,
            _ => return Ok(serde_json::Value::Null),
        };
        Ok(
            serde_json::json!({"connections":stats.connections,"requests":stats.requests,
            "reused_requests":stats.reused_requests,"failures":stats.failures,"setup_us":stats.setup_us}),
        )
    }
    pub fn disconnect(&self) -> Result<()> {
        self.persistent.disconnect()?;
        if let Some(q) = &self.quic {
            q.disconnect()?;
        }
        Ok(())
    }
}
