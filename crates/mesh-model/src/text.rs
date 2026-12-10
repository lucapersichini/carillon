//! Trusted local BPE configuration; no download, training or silent truncation.
use crate::Result;
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};
use tokenizers::{Tokenizer, models::ModelWrapper};
// The tokenizer.json of Qwen3 is 11 MB; it is authenticated by its digest before it is parsed.
const MAX_SOURCE: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy)]
pub struct TokenizerLimits {
    pub max_input_bytes: usize,
    pub max_tokens: usize,
    pub max_decoded_bytes: usize,
    /// Output-head/embedding row count, possibly larger than registered tokens.
    pub model_vocabulary_size: usize,
}
pub struct TextTokenizer {
    inner: Tokenizer,
    limits: TokenizerLimits,
}
impl TextTokenizer {
    /// SHA256 must identify a trusted local configuration, not an untrusted
    /// peer-supplied hash. Parser/model/scratch allocations are not an RSS cap.
    pub fn open(path: &Path, sha256: [u8; 32], limits: TokenizerLimits) -> Result<Self> {
        let mut bytes = Vec::new();
        File::open(path)?
            .take((MAX_SOURCE + 1) as u64)
            .read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes, sha256, limits)
    }
    pub fn from_bytes(bytes: &[u8], sha256: [u8; 32], limits: TokenizerLimits) -> Result<Self> {
        if bytes.len() > MAX_SOURCE
            || bytes.is_empty()
            || Sha256::digest(bytes).as_slice() != sha256
            || !(1..=65536).contains(&limits.max_input_bytes)
            || !(1..=4096).contains(&limits.max_tokens)
            || !(1..=262144).contains(&limits.max_decoded_bytes)
            || !(1..=1048576).contains(&limits.model_vocabulary_size)
        {
            return Err("invalid tokenizer source, digest or limits".into());
        }
        let mut inner = Tokenizer::from_bytes(bytes)?;
        if inner.get_truncation().is_some() || inner.get_padding().is_some() {
            return Err("tokenizer padding/truncation must be disabled".into());
        }
        let mut model = inner.get_model().clone();
        match &mut model {
            ModelWrapper::BPE(bpe) if bpe.dropout.is_none_or(|p| p == 0.) => bpe.resize_cache(0),
            _ => return Err("only deterministic BPE tokenizers are supported".into()),
        }
        inner.with_model(model);
        if inner
            .get_vocab(true)
            .values()
            .any(|id| *id as usize >= limits.model_vocabulary_size)
        {
            return Err("tokenizer ID outside model vocabulary".into());
        }
        Ok(Self { inner, limits })
    }
    pub fn registered_tokens(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        if text.len() > self.limits.max_input_bytes {
            return Err("tokenizer input byte limit".into());
        }
        let encoded = self.inner.encode(text, add_special_tokens)?;
        if encoded.get_ids().len() > self.limits.max_tokens {
            return Err("encoded token limit (no truncation)".into());
        }
        Ok(encoded.get_ids().to_vec())
    }
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        if ids.len() > self.limits.max_tokens
            || ids.iter().any(|id| {
                *id as usize >= self.limits.model_vocabulary_size
                    || self.inner.id_to_token(*id).is_none()
            })
        {
            return Err("decode token count or identifier limit".into());
        }
        let text = self.inner.decode(ids, skip_special_tokens)?;
        if text.len() > self.limits.max_decoded_bytes {
            return Err("decoded text byte limit".into());
        }
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn limits() -> TokenizerLimits {
        TokenizerLimits {
            max_input_bytes: 32,
            max_tokens: 8,
            max_decoded_bytes: 32,
            model_vocabulary_size: 3,
        }
    }
    fn source() -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,
            "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,
                "end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,
                "vocab":{"a":0,"b":1,"ab":2},"merges":[["a","b"]]}})).unwrap()
    }
    fn open(bytes: &[u8], limits: TokenizerLimits) -> Result<TextTokenizer> {
        TextTokenizer::from_bytes(bytes, Sha256::digest(bytes).into(), limits)
    }
    #[test]
    fn deterministic_merges_empty_and_decode() {
        let t = open(&source(), limits()).unwrap();
        assert_eq!(t.registered_tokens(), 3);
        for _ in 0..3 {
            assert_eq!(t.encode("ab", false).unwrap(), vec![2]);
        }
        assert_eq!(t.decode(&[2], false).unwrap(), "ab");
        assert!(t.encode("", false).unwrap().is_empty());
        assert_eq!(t.decode(&[], true).unwrap(), "");
    }
    #[test]
    fn count_bytes_ids_and_model_bounds_reject_without_truncation() {
        let mut l = limits();
        l.max_tokens = 1;
        l.max_input_bytes = 2;
        l.max_decoded_bytes = 1;
        let t = open(&source(), l).unwrap();
        assert!(t.encode("aba", false).is_err());
        assert!(t.encode("aa", false).is_err());
        assert!(t.decode(&[0, 1], false).is_err());
        assert!(t.decode(&[3], false).is_err());
        assert!(t.decode(&[2], false).is_err());
        l.model_vocabulary_size = 2;
        assert!(open(&source(), l).is_err());
        l = limits();
        l.max_tokens = 0;
        assert!(open(&source(), l).is_err());
    }
    #[test]
    fn corrupt_oversized_and_stochastic_configs_are_rejected() {
        let s = source();
        assert!(TextTokenizer::from_bytes(&s, [0; 32], limits()).is_err());
        assert!(open(b"{", limits()).is_err());
        assert!(open(&vec![0; MAX_SOURCE + 1], limits()).is_err());
        let mut v: serde_json::Value = serde_json::from_slice(&s).unwrap();
        v["model"]["dropout"] = serde_json::json!(0.5);
        assert!(open(&serde_json::to_vec(&v).unwrap(), limits()).is_err());
        v["model"]["dropout"] = serde_json::Value::Null;
        v["padding"] = serde_json::json!({"strategy":{"Fixed":8},"direction":"Right","pad_to_multiple_of":null,
            "pad_id":0,"pad_type_id":0,"pad_token":"a"});
        assert!(open(&serde_json::to_vec(&v).unwrap(), limits()).is_err());
    }

    #[test]
    fn special_token_policy_is_explicit_and_configured_truncation_rejects() {
        let mut v: serde_json::Value = serde_json::from_slice(&source()).unwrap();
        v["added_tokens"] = serde_json::json!([{"id":3,"content":"<s>","single_word":false,
            "lstrip":false,"rstrip":false,"normalized":false,"special":true}]);
        v["post_processor"] = serde_json::json!({"type":"TemplateProcessing",
            "single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],
            "pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],
            "special_tokens":{"<s>":{"id":"<s>","ids":[3],"tokens":["<s>"]}}});
        let mut l = limits();
        l.model_vocabulary_size = 4;
        let t = open(&serde_json::to_vec(&v).unwrap(), l).unwrap();
        assert_eq!(t.encode("ab", false).unwrap(), vec![2]);
        assert_eq!(t.encode("ab", true).unwrap(), vec![3, 2]);
        assert_eq!(t.decode(&[3, 2], true).unwrap(), "ab");
        assert!(t.decode(&[3, 2], false).unwrap().contains("<s>"));
        v["truncation"] = serde_json::json!({"direction":"Right","max_length":1,"strategy":"LongestFirst","stride":0});
        let error = open(&serde_json::to_vec(&v).unwrap(), l)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("padding/truncation"));
    }
}
