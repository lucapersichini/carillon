use crate::{ExpertKey, MAX_CATALOG, binding_key, identity::Binding, policy, unix_now};
use libp2p::{
    PeerId,
    kad::{
        ProviderRecord, Record, RecordKey,
        store::{Error, MemoryStore, MemoryStoreConfig, RecordStore},
    },
};
use std::{
    borrow::Cow,
    collections::HashSet,
    time::{Duration, Instant},
};
pub struct BoundedStore {
    inner: MemoryStore,
    allowed: HashSet<RecordKey>,
    ttl: Duration,
    pub rejected: u64,
}
impl BoundedStore {
    pub fn new(peer: PeerId, catalog: &[ExpertKey], ttl: Duration) -> std::io::Result<Self> {
        if catalog.is_empty()
            || catalog.len() > MAX_CATALOG
            || ttl.as_secs() < 2
            || ttl > Duration::from_secs(300)
        {
            return Err(crate::invalid("invalid discovery catalog/TTL"));
        }
        let allowed: HashSet<_> = catalog.iter().map(|k| k.record_key()).collect();
        if allowed.len() != catalog.len() {
            return Err(crate::invalid("duplicate expert key"));
        }
        let config = MemoryStoreConfig {
            max_records: 64,
            max_value_bytes: 1025,
            max_providers_per_key: 4,
            max_provided_keys: MAX_CATALOG,
        };
        Ok(Self {
            inner: MemoryStore::with_config(peer, config),
            allowed,
            ttl,
            rejected: 0,
        })
    }
    fn valid_record(record: &Record) -> bool {
        unix_now()
            .ok()
            .and_then(|now| Binding::verify_any(&record.value, now).ok())
            .is_some_and(|binding| {
                binding_key(binding.node_id) == record.key
                    && binding.address.ip().is_loopback()
                    && record.publisher.is_none_or(|p| p == binding.node_id)
            })
    }
}
impl RecordStore for BoundedStore {
    type RecordsIter<'a> = Box<dyn Iterator<Item = Cow<'a, Record>> + 'a>;
    type ProvidedIter<'a> = Box<dyn Iterator<Item = Cow<'a, ProviderRecord>> + 'a>;
    fn get(&self, key: &RecordKey) -> Option<Cow<'_, Record>> {
        self.inner.get(key).filter(|r| {
            Self::valid_record(r) && r.expires.is_none_or(|expiry| expiry > Instant::now())
        })
    }
    fn put(&mut self, mut record: Record) -> Result<(), Error> {
        if !Self::valid_record(&record) {
            self.rejected = self.rejected.saturating_add(1);
            return Err(Error::ValueTooLarge);
        }
        let now = unix_now().map_err(|_| Error::ValueTooLarge)?;
        let binding = Binding::verify_any(&record.value, now).map_err(|_| Error::ValueTooLarge)?;
        let end = Instant::now() + Duration::from_secs(binding.expires_at.saturating_sub(now));
        record.expires = Some(record.expires.unwrap_or(end).min(end));
        let instant = Instant::now();
        self.inner
            .retain(|_, r| r.expires.is_none_or(|t| t > instant));
        self.inner.put(record)
    }
    fn remove(&mut self, key: &RecordKey) {
        self.inner.remove(key)
    }
    fn records(&self) -> Self::RecordsIter<'_> {
        Box::new(
            self.inner
                .records()
                .filter(|r| Self::valid_record(r) && r.expires.is_none_or(|t| t > Instant::now())),
        )
    }
    fn add_provider(&mut self, mut record: ProviderRecord) -> Result<(), Error> {
        if !self.allowed.contains(&record.key)
            || record.addresses.len() > 2
            || record.addresses.iter().any(|a| !policy::allowed(a, false))
        {
            self.rejected = self.rejected.saturating_add(1);
            return Err(Error::MaxProvidedKeys);
        }
        let now = Instant::now();
        for old in self.inner.providers(&record.key) {
            if old.expires.is_some_and(|t| t <= now) {
                self.inner.remove_provider(&record.key, &old.provider);
            }
        }
        let end = now + self.ttl;
        record.expires = Some(record.expires.unwrap_or(end).min(end));
        self.inner.add_provider(record)
    }
    fn providers(&self, key: &RecordKey) -> Vec<ProviderRecord> {
        self.inner
            .providers(key)
            .into_iter()
            .filter(|r| r.expires.is_none_or(|t| t > Instant::now()))
            .collect()
    }
    fn provided(&self) -> Self::ProvidedIter<'_> {
        Box::new(self.inner.provided())
    }
    fn remove_provider(&mut self, key: &RecordKey, peer: &PeerId) {
        self.inner.remove_provider(key, peer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::NodeIdentity;

    fn key(id: u8) -> ExpertKey {
        ExpertKey::new([1; 32], 0, u32::from(id), [2; 32], 1)
    }
    fn node(id: u8) -> NodeIdentity {
        let pair = libp2p::identity::Keypair::ed25519_from_bytes([id; 32]).unwrap();
        NodeIdentity::from_bytes(&pair.to_protobuf_encoding().unwrap()).unwrap()
    }
    fn store() -> BoundedStore {
        BoundedStore::new(node(1).peer_id(), &[key(1)], Duration::from_secs(10)).unwrap()
    }
    fn provider(id: u8) -> ProviderRecord {
        ProviderRecord {
            key: key(1).record_key(),
            provider: node(id).peer_id(),
            expires: None,
            addresses: vec!["/ip4/127.0.0.1/tcp/9000".parse().unwrap()],
        }
    }
    fn record(id: u8) -> Record {
        let signer = node(id);
        Record {
            key: binding_key(signer.peer_id()),
            value: Binding::sign(
                &signer,
                [3; 32],
                "127.0.0.1:9001".parse().unwrap(),
                unix_now().unwrap(),
                60,
            )
            .unwrap(),
            publisher: Some(signer.peer_id()),
            expires: None,
        }
    }

    #[test]
    fn catalog_rejects_empty_duplicate_excess_and_invalid_ttl() {
        let peer = node(1).peer_id();
        for catalog in [vec![], vec![key(1), key(1)], (0..65).map(key).collect()] {
            assert!(BoundedStore::new(peer, &catalog, Duration::from_secs(10)).is_err());
        }
        for secs in [0, 1, 301] {
            assert!(BoundedStore::new(peer, &[key(1)], Duration::from_secs(secs)).is_err());
        }
    }

    #[test]
    fn providers_are_whitelisted_bounded_and_have_capped_expiry() {
        let mut store = store();
        let mut unknown = provider(2);
        unknown.key = key(2).record_key();
        assert!(store.add_provider(unknown).is_err());
        let mut remote = provider(2);
        remote.addresses = vec!["/ip4/192.0.2.1/tcp/9000".parse().unwrap()];
        assert!(store.add_provider(remote).is_err());
        let mut too_many = provider(2);
        too_many.addresses = vec!["/ip4/127.0.0.1/tcp/9000".parse().unwrap(); 3];
        assert!(store.add_provider(too_many).is_err());
        assert_eq!(store.rejected, 3);
        let latest = Instant::now() + Duration::from_secs(11);
        for id in 2..20 {
            let mut entry = provider(id);
            entry.expires = Some(Instant::now() + Duration::from_secs(3600));
            store.add_provider(entry).unwrap();
        }
        let entries = store.providers(&key(1).record_key());
        assert_eq!(entries.len(), 4);
        assert!(
            entries
                .iter()
                .all(|p| p.expires.is_some_and(|t| t <= latest))
        );
        assert!(store.providers(&key(2).record_key()).is_empty());
    }

    #[test]
    fn expired_providers_are_hidden_and_replaced_without_sleep() {
        let mut store = store();
        for id in 2..6 {
            let mut expired = provider(id);
            expired.expires = Some(Instant::now() - Duration::from_secs(1));
            store.inner.add_provider(expired).unwrap();
        }
        assert!(store.providers(&key(1).record_key()).is_empty());
        for id in 6..10 {
            store.add_provider(provider(id)).unwrap();
        }
        let entries = store.providers(&key(1).record_key());
        assert_eq!(entries.len(), 4);
        assert!(
            entries
                .iter()
                .all(|p| (6..10).any(|id| p.provider == node(id).peer_id()))
        );
    }

    #[test]
    fn binding_key_publisher_signature_and_endpoint_are_validated() {
        let mut store = store();
        let good = record(2);
        store.put(good.clone()).unwrap();
        assert_eq!(store.get(&good.key).unwrap().value, good.value);
        let mut altered = good.clone();
        altered.value[38] ^= 1;
        assert!(store.put(altered).is_err());
        let mut wrong_key = good.clone();
        wrong_key.key = binding_key(node(3).peer_id());
        assert!(store.put(wrong_key).is_err());
        let mut wrong_publisher = good;
        wrong_publisher.publisher = Some(node(3).peer_id());
        assert!(store.put(wrong_publisher).is_err());
        let signer = node(4);
        let mut remote = record(4);
        remote.value = Binding::sign(
            &signer,
            [3; 32],
            "192.0.2.1:9001".parse().unwrap(),
            unix_now().unwrap(),
            60,
        )
        .unwrap();
        assert!(store.put(remote).is_err());
        let mut expired = record(5);
        expired.value = Binding::sign(
            &node(5),
            [3; 32],
            "127.0.0.1:9001".parse().unwrap(),
            unix_now().unwrap() - 60,
            1,
        )
        .unwrap();
        assert!(store.put(expired).is_err());
        assert_eq!(store.rejected, 5);
    }

    #[test]
    fn expired_records_release_capacity_and_are_not_returned() {
        let mut store = store();
        for id in 1..=64 {
            store.put(record(id)).unwrap();
        }
        assert!(matches!(store.put(record(65)), Err(Error::MaxRecords)));
        let mut expired = record(1);
        expired.expires = Some(Instant::now() - Duration::from_secs(1));
        store.inner.put(expired.clone()).unwrap();
        assert!(store.get(&expired.key).is_none());
        assert_eq!(store.records().count(), 63);
        store.put(record(65)).unwrap();
        assert_eq!(store.records().count(), 64);
    }
}
