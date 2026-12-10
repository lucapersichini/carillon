# License compatibility and reproducibility

GitHub API inventory captured on 2026-10-21. The metadata license detector is a starting point, not an audit of every vendored file. Code-source audit coverage is explicitly stated in the companion documents. No upstream runtime source was copied into Mesh-MoE. matrixmultiply is consumed as a version-pinned Cargo dependency; full upstream engine execution was not reproduced.

| Project | Captured HEAD | GitHub detected license | Archived |
|---|---|---|---|
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | d454a204ef2b63af357744809c05af897611a72e | MIT | False |
| [kvcache-ai/ktransformers](https://github.com/kvcache-ai/ktransformers) | a694e718e8b3ec2e221277d674e369f3be38d2a4 | Apache-2.0 | False |
| [EfficientMoE/MoE-Infinity](https://github.com/EfficientMoE/MoE-Infinity) | 7ff99b101b995ec087fde7fccb20b56bdc9b5a64 | Apache-2.0 | False |
| [antirez/ds4](https://github.com/antirez/ds4) | 5379c1c9ac315f1540371b06a3db88491d4059ff | MIT | False |
| [microsoft/T-MAC](https://github.com/microsoft/T-MAC) | 7042f8f73330bd083bc1e4bc5ccb3f88a4904aee | MIT | False |
| [microsoft/BitNet](https://github.com/microsoft/BitNet) | 0b341e582afbf9e1011f24744b554c96a3477eb5 | MIT | False |
| [SJTU-IPADS/PowerInfer](https://github.com/Tiiny-AI/PowerInfer) | 8bd56d69906c9d2dba4d3bf6899763401e01a9a4 | MIT | False |
| [FMInference/FlexGen](https://github.com/FMInference/FlexLLMGen) | 004ffef82b46e8dc8685c55d0cdda650bdaf1269 | Apache-2.0 | True |
| [ilyra-ai/airllm](https://github.com/ilyra-ai/airllm) | 3dbf6d15e8fd393ed6091e3f8e790455c8fd0b7c | Apache-2.0 | False |
| [EricLBuehler/mistral.rs](https://github.com/EricLBuehler/mistral.rs) | 4c56e256dea8fa61f7457aedacc6ce5a96a4ffdd | MIT | False |
| [bigscience-workshop/petals](https://github.com/bigscience-workshop/petals) | 22afba627a7eb4fcfe9418c49472c6a51334b8ac | MIT | False |
| [learning-at-home/hivemind](https://github.com/learning-at-home/hivemind) | 4bd43b77895019b20d18d81d0d0c1a5ab9a10847 | MIT | False |
| [bluss/matrixmultiply](https://github.com/bluss/matrixmultiply) | 07f968c20e0df41e3fd694e9c47ef5368ec9eee1 | Apache-2.0 | False |

Mesh-MoE uses MIT for original code. MIT components require retention of their copyright/permission notice. Apache-2.0 components require applicable license/NOTICE preservation, modification notices and patent provisions. Do not relabel upstream code as wholly Mesh-MoE MIT. Review vendored files and transitive dependencies individually before distribution. Private hosting does not remove future redistribution obligations.

matrixmultiply package 0.3.10 declares MIT OR Apache-2.0; select MIT and retain license attribution when distributing it. rawpointer/autocfg licenses and exact checksums are recorded by their package sources/Cargo.lock. Maintain third-party notices as dependencies are added. No model weights are bundled. Model/dataset licenses are independent of engine code licenses.

AirLLM LICENSE was retrieved via GitHub API at 3dbf6d15e8fd393ed6091e3f8e790455c8fd0b7c and confirms Apache License 2.0. Its README badge points elsewhere; the actual pinned artifact resolves that ambiguity. Remaining source audits include native kernel layouts, predictor implementations and protocol schemas at exact captured revisions. Current source findings for GGML and some MoE-Infinity files came from mutable branches and are labeled accordingly. The captured SHAs are reproducibility targets, not a claim that all relevant source has been inspected.

The model identity path adds sha2 0.10.9 and getrandom 0.3.4 with exact transitive versions/checksums in Cargo.lock. Their upstream license artifacts and dependency licenses must be retained when packaging releases; no model weights or upstream offloading implementation is bundled.

## Authenticated transport dependency inventory

rustls0.23.46 declares Apache-2.0 OR ISC OR MIT; rcgen0.14.10 declares MIT OR Apache-2.0 (verified in the downloaded package manifests). ring0.17.14 declares Apache-2.0 AND ISC; retain its complete bundled licenses and applicable vendored-code notices when redistributing. time0.3.55 and all exact transitive versions are captured in Cargo.lock. No crypto source has been copied into this repository. Packaging must preserve applicable notices for the full dependency tree.

The 2026-10-22 feasibility review adds pinned Quinn, rust-libp2p, Candle and memmap2 source inventories in transport-discovery-and-fusion.md. Quinn/Candle/memmap2 declare MIT OR Apache-2.0; rust-libp2p declares MIT. GitHub's single auto-detected license field is not sufficient for a dual-license inventory. These are research candidates, not new Cargo dependencies; audit exact selected package/native/transitive notices when integrating them.

The subsequent QUIC increment actually adds Quinn0.11.12 (MIT OR Apache-2.0) and Tokio1.54.1 (MIT), verified in downloaded package manifests. quinn-proto0.11.19, quinn-udp0.5.16 and all exact transitive versions/checksums are in Cargo.lock. Retain complete applicable license notices when packaging; native rustls/ring obligations above remain. DHT/Candle/memmap2 are still research candidates, not dependencies. No upstream QUIC implementation was copied into Mesh-MoE source.

The discovery increment adds actual libp2p0.57.1 (MIT), its TCP/Noise/Yamux/Kademlia/Identify components (MIT), futures0.3.34 (MIT OR Apache-2.0), snow0.10.0 and yamux0.14.1 (Apache-2.0 OR MIT), plus ed25519-dalek3.0.0, curve25519-dalek5.0.0 and x25519-dalek3.0.0 (BSD-3-Clause). These declarations were checked through downloaded Cargo package metadata; retain BSD copyright, conditions and disclaimer as well as other applicable notices. SHA-256 and Tokio reuse existing dependencies. No upstream implementation was copied. Cargo.lock also records optional/target packages that are not necessarily active on the selected host; the chosen active discovery tree uses TCP/Noise rather than libp2p-quic/cloud-LC. Candle/memmap2 remain research candidates. A full redistributable third-party notice bundle remains required before packaging a public release.

Windows telemetry evaluation adds target-Windows development dependencies only:
Microsoft tracelogging=1.2.4 and tracelogging_macros=1.2.3, both MIT, source revision
bdd914bd827ff6b9d6d65972d622834fdf04518a for tracelogging and
4d3c8b02da568d34daf977db7052a819ab4b18ec for macros (etw/rust in microsoft/tracelogging),
Cargo.lock checksums retained. No vendored code or production telemetry dependency.
See docs/benchmarks/windows-etw.md for measured capabilities and limitations.

The subsequent runtime integration adds the same MIT tracelogging=1.2.4 as an
optional Windows normal dependency, gated by `windows-etw`; default production
dependency graph still excludes it. Macro revision and package checksums above
remain unchanged. This updates the earlier development-only scope; see ADR0021.

Fresh Windows11 client deployment requires VCRUNTIME140.dll for the current MSVC
artifact. The lab downloaded Microsoft's signed VC14x64 Redistributable
14.51.36247.0 and installed it only in dedicated guests; installer/ISO/VHDX files
are ignored local artifacts, not vendored or relicensed under Mesh-MoE's license.
[Microsoft's runtime documentation](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
describes prerequisites and separate redistribution conditions. Review those
conditions before bundling an installer/runtime into any public release.
Windows11 Enterprise Evaluation is a90-day OS evaluation, not a free permanent
OS license; no activation workaround or license extension is implemented.
# Gated reference follow-up (2026-10-24)

The source inventory for [ADR0022](../adr/0022-gated-expert-reference.md) adds
Transformers v4.44.2, commit `174890280b340b89c5bfa092f6b4fb0e2dc2d7fc`,
`src/transformers/models/mixtral/modeling_mixtral.py` (Apache-2.0). Architecture
formulas were used to write independent Rust primitives; no upstream source,
model weights or new packages are distributed by this change. A future checkpoint
requires a separate pinned license/revision review. The synthetic hand-authored
fixture is project code, not pretrained model data.
# Real matrix import (2026-10-24)

`mesh-model` adds safetensors0.6.2 (Apache-2.0), serde_json1.0.151 (MIT OR
Apache-2.0) and zmij1.0.23 (MIT), verified from downloaded package manifests;
exact versions/checksums and existing serde dependencies are in Cargo.lock.
These packages are not dependencies of mesh-peer/mesh-cli unless explicitly
integrated later. Preserve applicable package notices when distributing builds.

The isolated [OLMoE experiment](../benchmarks/olmoe-expert.md) selects
`allenai/OLMoE-1B-7B-0924` at `6d84c48581ece794365f2b8e9cfb043c68ade9c5`;
the pinned README declares Apache-2.0. No model weights are committed. An older
config-index revision `004807ce09fc9324f347c01a21be18304e6b65a6` was inspected
but lacked README/license metadata, so actual extraction uses the newer fully
documented revision above. Future weight redistribution needs retained model
license/notices. Do not infer licenses for other checkpoints from this model.

Transformers v4.45.2 at `53fad641cfdb5105e2470bcf3ef17ea8e25cc300`,
`src/transformers/models/olmoe/modeling_olmoe.py` (Apache-2.0), supplies the
architecture reference. No source is copied. Existing PyTorch2.12.0+cpu is used
only for the optional development oracle, not bundled or added to runtime.

Real peer integration (ADR0026) activates these existing importer dependencies
only with mesh-peer `real-model`; serde_json becomes a normal mesh-model
dependency for local catalog parsing. No new package versions, DwarfStar source,
model weights or Python runtime dependency are introduced. Existing model/package
license and notice obligations still apply to future redistribution.

## Natural-text development oracle (2026-10-25)

Transformers v4.46.0 at `c2820c94916e34baf4486accae74760972183a2f`,
`src/transformers/models/olmoe/{modeling_olmoe,configuration_olmoe}.py`
(Apache-2.0), is the first-attention architecture reference. Rust implements the
mathematics independently; no upstream source is copied or bundled.
The same pinned Apache-2.0 OLMoE checkpoint supplies selected embedding rows,
normalization vectors and attention matrices, stored only in ignored local data.
The optional Python oracle adds tokenizers0.22.1 (Apache-2.0), installed into an
isolated ignored development directory; [published package metadata](https://pypi.org/project/tokenizers/0.22.1/).
Tokenizer data comes from the pinned model repository. No tokenizer/Python
package, model weights or downloaded data is added to the production build or
distributed in Git. A future model/package distribution needs its own notices.

## Optional native BPE dependency (2026-10-25)

ADR0033 now adds the Rust `tokenizers =0.22.1` crate only with
`mesh-model/text-tokenizer`; the earlier paragraph describes the historical
Python-only experiment. Crate VCS metadata and release tag identify commit
`afaae088837b277c19f90604a1111a272838857b`.
[Pinned upstream Cargo metadata](https://github.com/huggingface/tokenizers/blob/afaae088837b277c19f90604a1111a272838857b/tokenizers/Cargo.toml)
declares Apache-2.0. Disable defaults and select `fancy-regex`; hub HTTP,
Oniguruma and C++ training acceleration are absent from this feature selection.
No upstream code is copied into project sources; model/tokenizer data stays local.

The locked addition is42packages with no existing package/version removed.
[Resolved package declarations](../benchmarks/native-tokenizer-results/dependency-licenses.json)
retain exact versions, reported license expressions and selected tokenizer
features. Declared choices are permissive MIT/Apache/BSD/Zlib/BSL/Unlicense
families; slash-style legacy dual expressions are retained verbatim. This records
dependency metadata, not a source-by-source legal audit. Optional binary/package
redistribution still needs applicable license texts/notices; the project MIT
license does not relicense dependencies or the pinned Apache-2.0 tokenizer data.

## Opt-in cloud full-checkpoint laboratory dependencies

The pinned OLMoE checkpoint remains Apache2. Cloud-only reference/package
manifests add PyTorch2.5.1+cpu (BSD-style), NumPy1.26.4 (BSD3), pip/setuptools
(MIT) and their pinned packaging/runtime dependencies. Sources and hashes are
recorded in `cloud-pilot/full_checkpoint/sources.json`; this repository
commits metadata, not their binary wheels or model weights. Wheels are fetched
from official PyPI/PyTorch endpoints directly inside cloud and used only in the
isolated laboratory. They are not Rust production dependencies, linked into the
runtime, or bundled into a desktop release. Review transitive notices before
redistributing any future combined binary/package image. Numerical model loading
parses BF16 tensor data and does not execute checkpoint Python/pickle code.


## Optional faer CPU evaluation (2026-10-28)

faer0.24.4 is MIT, pinned archive revision0539947ffb757a739d7e703a7d2fa0c792a909c1.
The40new locked packages' version/license metadata is recorded in
[faer-dependencies.json](faer-dependencies.json). Expressions are MIT,
MIT OR Apache-2.0, historical MIT/Apache-2.0 and Zlib OR Apache-2.0 OR MIT;
all offer a compatible MIT option. Preserve applicable upstream notices when
redistributing dependencies. No upstream implementation was copied. Existing
project MIT license/default dependency activation remains unchanged; faer-cpu
is off by default. Metadata was read from downloaded pinned crate manifests,
not inferred from repository names or an unrelated version.
