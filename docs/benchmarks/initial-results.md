# Initial local CPU measurements

2026-10-21, Windows11 i7-1355U; see environment.json. Release, f32, one thread, 16 experts/top2, seed42, 100 measured inferences after three warmups. Single run; no confidence intervals and no controlled power/thermal policy. Means include routing, two expert operations, aggregation and temporary allocations. Initialization is generated model construction, not SSD loading or isolated backend setup.

| Input/hidden | Backend | Mean inference us | Model initialization us | Weight bytes |
|---|---|---:|---:|---:|
| 32/128 | rust-reference-f32 | 15.757 | 954.8 | 536576 |
| 32/128 | rust-blocked-f32 | 13.888 | 630.2 | 536576 |
| 32/128 | matrixmultiply-f32 | 18.399 | 1032.9 | 536576 |
| 256/1024 | rust-reference-f32 | 923.271 | 46955.7 | 33652736 |
| 256/1024 | rust-blocked-f32 | 954.099 | 50446.9 | 33652736 |
| 256/1024 | matrixmultiply-f32 | 984.161 | 37531.1 | 33652736 |
| 1024/4096 | rust-reference-f32 | 18494.005 | 658425.1 | 537264128 |
| 1024/4096 | rust-blocked-f32 | 13523.093 | 704491.1 | 537264128 |
| 1024/4096 | matrixmultiply-f32 | 16254.485 | 732418.1 | 537264128 |

matrixmultiply regressed small/medium shapes and improved large shape in this run; blocked also varied by shape. Keep reference as default and preserve alternatives for experiments. Batch-one GEMM packing and changed accumulation costs need broader characterization. No quantization, disk load, process RSS or full-LLM throughput was measured.

Loopback results in loopback-results.json come from ten separate compare processes against one sequential serving process. Each process measures ping, one cold local inference and a mixed inference (one remote/one local expert); the remote process becomes warm across runs. Serialization measures 1000 in-memory encode+decode round trips averaged per request. Loopback is not LAN, and neither cold/warm conditions nor compute overlap are controlled enough for generalized speed claims. Both peers own full weights. Bounded stalled-peer and disconnection behavior are tested separately.
