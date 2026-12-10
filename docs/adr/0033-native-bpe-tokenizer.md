# ADR0033: optional native tokenizer and explicit model ID contract

Status: accepted for local deterministic BPE inference, 2026-10-25.

Use Hugging Face `tokenizers =0.22.1`, matching the existing Python reference,
instead of implementing BPE/Unicode normalization again. Cargo feature
`mesh-model/text-tokenizer` is off by default. Disable dependency defaults and
enable only `fancy-regex`: no tokenizer HTTP hub, Oniguruma or C++ training
acceleration is enabled. This adds42locked packages only to the optional graph;
the ordinary runtime and synthetic CLI retain their previous dependency path.
Resolved feature/license metadata is retained with PERF-046.

`TextTokenizer` loads a trusted local JSON snapshot, verifies SHA256 and caps
source bytes at8MiB. The digest is a provenance requirement, not authenticity
when both JSON and hash come from an untrusted peer. Only deterministic BPE
models are admitted; reject dropout, preconfigured truncation and padding.
Disable the BPE string-result cache so input text is not retained in its entries.
Parser/model metadata and internal scratch remain outside any RSS guarantee.

Callers explicitly supply input-byte, token-count, decoded-byte and model-row
limits, within hard ceilings. Encoding checks input bytes before calling the
library and rejects excess tokens without silently truncating. Decode validates
IDs and input count first and checks returned text bytes afterward. Output limits
are semantic checks after library work, not allocation/time ceilings. Trusted
regex/normalization configuration can allocate additional scratch. The API is
not an endpoint for loading peer-supplied tokenizer definitions.

Add/skip special tokens are explicit booleans per call. No implicit BOS/EOS,
chat template, prompt formatting, sampler or generated-token loop. Decode can
normalize text or replace incomplete byte sequences according to the trusted
tokenizer; it need not reproduce arbitrary original text byte for byte. OLMoE's
registered tokenizer count50280 differs from50304embedding/head rows: unused
IDs are rejected instead of silently dropped. Preserve this distinction in a
future generation policy.

Four feature-gated tests cover deterministic merges/empty input, admission/ID
bounds, corruption/stochastic configuration and explicit special-token policy.
The development example checks28encode/56decode cases against the Python
binding on the identical pinned tokenizer artifact. This is **binding parity**,
not an independent BPE algorithm oracle. The feature is tested on Windows and
Linux in CI, with real local fixture evidence in PERF-046.

Metadata-only `plan-olmoe` separately checks validated layout arithmetic against
the checkpoint index, with explicit caller RAM/disk values. It does not load or
reserve weights, enforce process memory or implement full-model offload. Only
two real Transformer layers currently execute. Native tokenization does not make
the truncated diagnostic network a complete language model. Next implement
remaining-layer admission/loading with bounded selected-weight tests before
claiming generation or cooperative capacity.
