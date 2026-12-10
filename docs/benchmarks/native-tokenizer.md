# Native tokenizer parity and model-layout admission

`TextTokenizer` is an opt-in Rust wrapper around pinned Hugging Face tokenizers
0.22.1. It operates on trusted local SHA256-checked BPE JSON and adds no Python
dependency or runtime download. Default builds do not activate this dependency.
The [ADR](../adr/0033-native-bpe-tokenizer.md) defines ID/limit/privacy semantics.

## Reproduce text parity

Reuse the trusted natural-text fixture and isolated development Python package
from [the earlier oracle](olmoe-natural.md). Create a new output directory:

```powershell
python benchmarks/olmoe-tokenizer-oracle.py --source .local-lab/olmoe-natural-20261025 --output .local-lab/olmoe-text-20261025 --tokenizers-path .local-lab/natural-python
cargo run -p mesh-model --example compare-tokenizer --features text-tokenizer --release --locked -- .local-lab/olmoe-text-20261025
```

Omit `--tokenizers-path` if tokenizers0.22.1 is already installed in the selected
development environment. Python is fixture preparation only; the Rust example
needs no Python, model weights, guest, cloud, administrator or network access.
Its feature is `text-tokenizer`, absent by default; disable by omitting it and
not invoking the API/example. No normal mesh-cli/mesh-peer behavior changes.

The tokenizer JSON is from pinned `allenai/OLMoE-1B-7B-0924` revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`, Apache-2.0. Its SHA256 is
`a094266ac6c4982efba277bc251349a5a6d6ad37efb39a2a90f53d8be2a40a40`,2115417bytes.
There is no new artifact download. Compare empty text, ordinary text, Italian,
NFC composed/decomposed accents, whitespace, code, numbers, CJK, Arabic, emoji,
literal EOS/padding and NUL with both add-special settings and both decode-skip
settings. Every ID and decoded string must equal the Python binding. The two
bindings share the same tokenizer project: this is parity and wrapper validation,
not independent verification of the BPE algorithm or generated-text quality.

All28encodes/56decodes and148IDs agree. Four unregistered/out-of-range IDs and
an oversized input reject. The configuration registers50280tokens while the
model has50304rows; the gap must not be sampled as if it had decodable tokens.
No chat template or BOS/EOS/generation policy is silently added.

Source cap8MiB, input cap65536bytes,4096tokens and decoded-text cap262144bytes
in this example. Encoding output count and decoded byte length are checked
after library processing: these are not internal allocation or CPU-time caps.
Source/model/parser/scratch/metadata and RSS are separate. Disable BPE result
caching; text/IDs can still exist in caller allocations and process memory.
Prepared tokenizer/corpus files remain ignored locally. The reproducible harness
contains generic test strings, not captured user prompts; published result
artifacts contain aggregate results and license/feature metadata only.

## Metadata-only capacity diagnostic

```powershell
cargo run -p mesh-model --example plan-olmoe --release --locked -- .local-lab/olmoe-natural-20261025 24576 FREE_DISK_MIB
```

Supply the current free disk space in MiB explicitly; the example does not probe,
allocate or reserve resources. The other number is a chosen24GiB RAM budget,
not detected available RAM. Its validated OLMoE layout (16layers,64experts,
untied embeddings/head, full Q/K/V/O and four norms per layer) exactly agrees
with the trusted BF16 index's13838323712weight bytes. This is not a general
checkpoint loader or a measurement of all source files/RSS.

The report separates full F32 weights, non-expert dense weights, KV for4096
positions, a256MiB scratch allowance,512MiB loader allowance and4GiB reserve.
An illustrative SSD scenario retains the dense weights and840MiB expert cache;
it is marked `runtime_implemented:false`. Disk assumes BF16 weights plus512MiB
staging and64MiB header/filesystem allowance; raw duplicate downloads are extra.
Full residency fails the chosen RAM budget. The current free development-volume
snapshot also fails full-source staging; see actual bytes in PERF-046.

This does not block bounded fixtures that fetch only experts actually selected
for a short prefix, or eventual partitioned storage across independent peers.
It does prevent treating a capacity estimate as an implemented full loader or
proof that any working set is resident. Existing inference still runs only two
real layers. Remaining-layer execution, model-wide storage/admission and a
complete generation loop are the next work; native tokenization alone is not it.

Timings, checks, environment, dependency inventory and capacity arithmetic are
indexed as **PERF-046** in [the single performance index](performance-index.md).
