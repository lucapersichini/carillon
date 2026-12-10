# Expert offloading

Revisions/licenses: [repository-pins.json](repository-pins.json). Capabilities are upstream documentation unless marked source-inspected. External projects were not run or benchmarked.

## MoE-Infinity

https://github.com/EfficientMoE/MoE-Infinity ; Apache-2.0.
Read README.md, LICENSE, pinned ARCHITECTURE.md at 7ff99b101b995ec087fde7fccb20b56bdc9b5a64 and current moe_infinity/memory/offloading_policy.py. Predictor/prefetch source not directly inspected.

Documented GPU expert execution with RAM/SSD offloading, activation traces, prefetch, I/O threads, single-server multi-GPU and quantized INT4/FP4/MXFP4 paths depending on model. README explicitly excludes multi-node inference; CPU RAM as a storage tier does not establish complete CPU-only inference.

Source-inspected current LRU uses OrderedDict, promotes get to MRU and evicts oldest at capacity; ARC is also defined. Capacity is item count, not bytes: heterogeneous expert sizes need a byte budget. Pinned architecture identifies C++/CUDA engine, tracer/predictor/prefetcher and shared expert/KV memory coordination. Reuse concepts, not a GPU cache implementation copied into Rust. Integration high because of Python/PyTorch/CUDA and model-specific native layouts; maintenance and format coverage require auditing.

Sources: https://github.com/EfficientMoE/MoE-Infinity/blob/7ff99b101b995ec087fde7fccb20b56bdc9b5a64/ARCHITECTURE.md ; https://github.com/EfficientMoE/MoE-Infinity/blob/main/moe_infinity/memory/offloading_policy.py

## ds4 / DwarfStar

https://github.com/antirez/ds4 ; MIT, preserve GGML attribution if adapting code.
Read README.md; Makefile and ds4.c at 5379c1c9ac315f1540371b06a3db88491d4059ff; current ds4_ssd.c.

Documented Metal/CUDA/ROCm and model-specific GGUF files, SSD expert streaming, layer pipeline parallelism and specialized multi-Mac RDMA configurations. General GGUF compatibility is not established. Source-inspected pinned Makefile lines249-254 defines a CPU-only target using CPU_CORE_OBJS; ds4.c has DS4_NO_GPU guards. CPU-only build exists, but was not compiled or validated here.

Pinned ds4.c metal_graph_stream_pread_range validates file ranges, reads bounded 1MiB blocks and handles EINTR. Preparation can use pread/readahead/page-in; pthread joins collect bytes/times and release structures. Current ds4_ssd.c parses cache expert counts/GiB with validation; this alone proves neither LRU nor a full RSS limit. Reuse range validation, bounded buffers and overlapped loading. Local GPU graph streaming and layer partitioning require substantial redesign for remote expert scheduling. Autoregressive routing can leave little overlap and saturate storage; measure cold/warm demand. Beta, narrow and evolving model support increases maintenance risk.

Sources: https://github.com/antirez/ds4/blob/5379c1c9ac315f1540371b06a3db88491d4059ff/Makefile ; https://github.com/antirez/ds4/blob/5379c1c9ac315f1540371b06a3db88491d4059ff/ds4.c

## PowerInfer

Requested https://github.com/SJTU-IPADS/PowerInfer now redirects to Tiiny-AI/PowerInfer; MIT.
Read README.md. Next audit: smallthinker/README.md and activation prediction/CPU-GPU partition code.

Documented activation locality and consumer-GPU hybrid CPU/CUDA/ROCm execution, sparse/ReLU model assumptions and newer sparse MoE work. Complete CPU-only behavior and arbitrary pretrained-model compatibility were not established. Reuse frequency traces and hot/cold placement ideas; neuron sparsity is not expert sparsity. Quantization, RAM residency and disk behavior are model-specific and need direct inspection. Integration high for whole runtime; conceptual scheduling adaptation is smaller. Headline speedups are not Mesh-MoE results.

Source: https://github.com/SJTU-IPADS/PowerInfer/blob/main/README.md

## FlexGen / FlexLLMGen

Requested https://github.com/FMInference/FlexGen redirects to FlexLLMGen and is archived; Apache-2.0.
Read README.md and LICENSE. Next audit: flexllmgen offload scheduler, compression and memory placement.

Documented CPU/GPU/disk hierarchy, compressed weights and movement schedules for throughput-oriented large batches on limited-memory GPUs. Small-batch latency can be much worse. Complete CPU-only MoE expert support was not established. Reuse transfer scheduling and separate throughput from latency. Whole Python/GPU stack integration is high complexity; archived upstream adds maintenance responsibility. Compression layouts must be inspected before adaptation.

Source: https://github.com/FMInference/FlexGen/blob/main/README.md

## AirLLM

https://github.com/ilyra-ai/airllm ; Pinned LICENSE retrieved via GitHub API confirms Apache-2.0 (the README badge points elsewhere).
Read README.md. Next audit: layer splitting, selective expert loading and serialized shards.

Documented incremental loading, sparse-MoE per-expert streaming and a CPU inference path; some model recipes explicitly require CUDA/flash-attn and constrained Transformers versions. CPU support does not validate every listed recipe. Low VRAM does not bound total RAM, download size, disk traffic or decoding latency. Quantization/compression are path-dependent and untested here. Reuse selectively loadable shards and separate conversion from inference; avoid Python/model remote code in peer protocols. Integration high and model dependency churn is a maintenance risk.

Source: https://github.com/ilyra-ai/airllm/blob/main/README.md

## Engineering decision for storage

Start Rust-owned byte-bounded RAM residency, immutable content-addressed expert files, lazy loading, integrity checks, LRU, pinning and single-flight concurrent loading. Reserve memory before load, including transient copies and backend packing. Record cache hits/misses, bytes read and peak allocations. mmap is optional and does not enforce resident RAM limits. Measure cold file, process-warm and RAM-cache-hit execution separately. Add prediction only after traces show useful reuse/overlap. An SSD stores weights; CPU/GPU executes them after loading/mapping.

Implemented local subset: `mesh-storage` streams directly into decoded f32 tensors and bounds pinned/in-flight expert payload. Backend scratch and OS page cache are explicitly outside this budget; process-wide enforcement remains future work. No upstream offloading code was copied. See ADR0004 and the measured cache working-set experiment in docs/benchmarks/ssd-cache.md.
