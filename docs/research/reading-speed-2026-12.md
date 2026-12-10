# Reading a prompt faster on the Qwen3.6 ring: what was checked (2026-12-03)

The owner, before building "two threads on different pieces of the text": check that nothing is being missed about reading, in the way the ring is distributed or in known techniques. **Status: a survey and local measurements; since then built: the signed kernel (PERF-328), the reading lanes (PERF-329, off until the ring), the count of the time in the sums (PERF-330).** Our measurements are in the [performance index](../benchmarks/performance-index.md) (PERF-325 to PERF-327). Everything attributed to a source below is the source's number, read by a research agent and **not verified by us**.

## Where a long read's time goes on the ring of 16 (measured)

About 6.7 ms a row: about 4.9 ms of computing on two threads and about 1.7 ms of waiting for sums that computing does not cover (PERF-303, 4,000 tokens, about 148 tokens a second). The sums of 1,024 rows, timed alone, take about 4.6 s a pass, nearly as long as the computing (PERF-303).

## The ring said (PERF-331, the same day)

A read's pass is in its sums 90 to 99 percent of the time (node 0's exchange thread, about 5.66 s a 1,000 rows), one sum after another, each using about half of the 1 Gbit/s card: **the sums set the pace of a read**, and they are the uncovered wait below. Faster computing (the signed kernel, the lanes) changes a read by a few percent until long sums can go two at a time.

## What could shorten it

| Way | Same output | Expected gain on reading | Basis |
|---|---|---|---|
| The integer kernel with signed weights read from memory and an unsigned input (each sum starts from a constant of the weights) | yes (same integers, same float steps) | about 1.3 to 1.5 times the matrix products, so about 1.15 times a read; writing's products too | our micro-benchmark only (PERF-326); not in the engine; Zen 4 not measured |
| The two computing threads on different pieces of the text | yes | about 1.15 to 1.4 times | PERF-325: laptop upper bound 1.16 to 1.24; ring not measured |
| Finding and removing the uncovered wait | yes | at most about 1.3 times | cause not established; needs a time line of every sum on the ring |
| Cheaper long sums on Windows (larger datagrams where the network takes them, a larger window; send offload is built already, PERF-288) | yes | unknown; matters on Windows PCs, where long sums spend most of their time sending (PERF-327, PERF-330) | two processes on one laptop only |
| The PC's integrated GPU for the matrix products while reading | to be shown; integer sums make it look possible | from nothing to several times, by the GPU | sources below; office PCs' hardware unknown |
| A grid for reading: stages of layers, each split among a few nodes | no (sums grouped otherwise round otherwise) | about 1.15 to 1.3 times, more room under the network; about 1.6 GB more a node | derived; [Seesaw](https://arxiv.org/pdf/2503.06433) reports 1.36 times on average on 8 GPUs |
| The linear layers' state update in chunks ([the WY form](https://arxiv.org/html/2406.06484v5)) | no (float order changes) | a few percent (the update is about 11 percent of a node's read) | llama.cpp reports [+3 to 14 percent on this model with CUDA](https://github.com/ggml-org/llama.cpp/pull/26001) |
| Fewer experts while reading | no, needs the quality check | about 1.07 times at 6 of 8 | [one paper's coding score held at 6 and fell at 4](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf), on another model |
| Shortening the text before reading ([code compression](https://arxiv.org/html/2510.00446v1)) | no | large, by what is cut | the model sees other text; a risk for code editing |

Gains do not simply multiply: with the computing faster, the sums become the bound.

## Integrated GPUs and NPUs (sources, not verified)

- One blog measured this model, 4-bit, reading on a recent strong Intel integrated GPU (Arc B390, Vulkan) at 633 tokens a second against 102 on the CPU with 16 threads: [measurement](https://grigio.org/benchmarking-llama-cpp-backends-on-intel-panther-lake-vulkan-vs-sycl-vs-openvino-vs-cpu/).
- Older Iris Xe graphics report [far lower figures on a 7B model](https://github.com/ggml-org/llama.cpp/discussions/10879), without a comparable CPU figure.
- Vulkan asks for correctly rounded add, multiply and conversion but allows fusing unless told not to ([specification](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html)): identical results look possible with exact integer sums, to be tested per driver (inference).
- NPUs: [prefill on an AMD NPU](https://arxiv.org/pdf/2606.11357) beat a small integrated GPU up to 2 times and a larger one 0.4 to 1.4 times, with other number formats.

## Checked and found small

- What every node computes more than once: the full attention's keys and values (2 key/value heads for 16 nodes), about 3 percent of a read, and the router, about 2 percent (derived from the code); sharing either needs one sum more a layer.
- Experts batched over a pass's rows: built already (PERF-275).
- More parts in a pass: 2.5 percent at most (PERF-303). Tiles in the integer product, rows batched through the attention's cache: nothing (PERF-299). Cheaper rounding of the sums: about 1 percent on the ring (PERF-306).
