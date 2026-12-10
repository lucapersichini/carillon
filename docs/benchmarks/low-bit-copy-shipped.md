# Shipping the 4/5 copy to the nodes instead of the BF16 weights cuts an archive to 0.41, the preparation and delivery by 3 minutes and an owner's start to 6.6 seconds, with the same logits; one user is 2.2% slower than in the earlier launch

2026-11-04, fifty-fifth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-148](performance-index.md). The ninth test of [ADR 0097](../adr/0097-low-bit-weights-what-is-tested.md): in [PERF-147](low-bit-copy-only.md) each node received the BF16 shard (7.455 GB) and built its copy at start; here the coordinator turns its converted experts into copies once and gives the nodes those files. Machine-readable summary: [low-bit-copy-shipped-results.json](low-bit-copy-shipped-results.json); the raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (AMD EPYC 9R14), original BF16 OLMoE, every expert on two owners (512 on each), the defaults of ADR 0095, the glibc set, the `4/5` copy with the plain fit, of the committed tree `0fcc795` (the 127 tests of the engine library passed on Linux first). The new pieces: the `lowbit-ship` tool (`mesh_model::convert_catalog`) turns a converted catalog of BF16 experts into a catalog of their copies in place: each expert file is authenticated against its digest, its copy built, and the file replaced by the arrays of the copy (codes and scales as U16 tensors) in the same safetensors container; `catalog.json` (`expert_dtype: lowbit`, `expert_copy`) and the `catalog_sha256` of the checkpoint manifest are rewritten. A node opens such a catalog, authenticates each file by the digest it lists like any other, loads the copy with every length, shape and bit count checked, and its experts never have BF16 weights. The job gets `lowbit_copy` for the preparation, the delivery and the owner (which must report that setting, only the copy, for every expert it holds). Two blocks of owners, restarted between them, with users on nodes 0 to U-1 (8 generations of 32 tokens, the prompt of user k being k mod 3), rounds 1, 2, 4, 1 and then 1, 4, 2, 1: 8 rounds, nothing scored. The comparison is PERF-147's copy-only blocks (another launch of the same method).

## Result 1: the checks

Every owner and user was as asked (the setting `4/5`, 512 experts held, only the copy, the glibc binaries, the rows from the four owners); no problem in the 16 user runs. **The logits are the same as PERF-147's copy-only blocks, for each of the three prompts** (one hash each): the files hold the arrays that the owner used to build.

## Result 2: the transfer and the preparation

| | Shipped copy (PERF-148) | BF16 shard, copy built at start (PERF-147) |
|---|---:|---:|
| Expert files of the converted catalog (1,024 experts) | **4.061 GB** (0.315 of 12.885) | 12.885 GB |
| Archive a node receives | **3.043 GB** | 7.455 GB |
| Ratio of the archives | **0.408** | |
| Conversion to BF16 files | 99.8 s | 97.6 s |
| `lowbit-ship`, all 1,024 experts | **39.9 s** | |
| Preparation and delivery (conversion, archives, upload, download, extraction) | **291 s** (4 min 51 s) | 469 s (7 min 49 s) |

## Result 3: the owner

Mean of the four owners, the two blocks (GiB):

| | Shipped copy | PERF-147: copy built at start | PERF-147: exact |
|---|---:|---:|---:|
| Time from the start of the owners to the first round of users | **6.6 s** (6.5 and 6.7) | 22.5 s | 14.1 s |
| Bytes the owner reports for its 512 experts | 1.891 | 1.891 | 4.514 |
| Anonymous memory at ready | **2.079** (2.081 and 2.077) | 2.171 | 4.700 |
| cgroup peak, loading included | **2.111** | 2.203 | 4.745 |

The shipped owner is ready in under a third of the time of the owner that builds the copy, and in half the time of the exact owner (which compiles the 12-bit layout of its weights); it holds 0.09 GiB less than the owner that built the copy (the build's scratch, which does not stay).

## Result 4: the speed

Tokens a second of each user, mean of the rounds (4 for one user, 2 for two and four):

| Users | Shipped copy | PERF-147 copy alone | Ratio |
|---:|---:|---:|---:|
| 1 | 45.96 | 47.01 | **0.978** |
| 2 | 32.07 | 32.51 | 0.986 |
| 4 | 21.32 | 21.39 | 0.997 |

The four one-user rounds of this launch are 45.99, 46.05, 45.83 and 45.95; PERF-147's copy-only blocks gave 46.67, 46.99, 47.28 and 47.12, its blocks with both forms 46.87 to 47.26. The gap is not the scatter within a launch. The launches differ on their own: the exact owner gave 36.4 tokens a second in PERF-146 and 36.9 in PERF-147, 1.5% apart, with the same code on other instances. The code that runs is the same (the same arrays, the same kernel); what is not separated here is the launch from the way the arrays are loaded (read from a file into a vector, against built in place). **Update 2026-11-05 ([PERF-149](performance-index.md)):** on the ring of sixteen the shipped copy gave 58.14 tokens a second for one user (0.988 of the 58.82 of the copy built at start, PERF-145) and 0.997, 0.985, 0.978 of it for 2, 4 and 8 users; the attempt before it, lost in the collection, had given 59.02 (1.003): the same code moved 1.5% from launch to launch, and the gap here is put down to the launches.

## Against the prediction written first (ADR 0097)

| What | Predicted | Measured |
|---|---|---|
| `lowbit-ship` for 1,024 experts | 50 s (30 to 100) | **39.9 s** |
| Expert files over before | 0.29 to 0.33 | **0.315** |
| Archive of a node | 3.04 GB (2.9 to 3.2); 0.41 of PERF-147's | **3.043 GB; 0.408** |
| Preparation and delivery | 5 min 45 s (4:30 to 7:00) | **4 min 51 s** |
| Owner ready | 12 s (8 to 16) | **6.6 s** (below the range) |
| Anonymous memory at ready | 2.17 GiB (2.10 to 2.30) | 2.079 GiB (just below) |
| cgroup peak at most | 2.25 GiB | **2.111 GiB** |
| Logits as PERF-147's | 97% | **yes** |
| Speed within 1% of PERF-147's | 90% | **no: 0.978 / 0.986 / 0.997** |

## By the rules written before

- *Faithful and smaller*: the logits are equal, the memory is 0.96 of PERF-147's (the rule: at most 1.03), the archive is 0.408 (at most 0.45) and the owner is ready before PERF-147's (6.6 s against 22.5). **The speed criterion (within 2%) is not met by the letter at one user: 0.978, 2.2% below** (0.986 and 0.997 for two and four users). I treat the gap as the difference between launches, not as a property of the copies, because the arrays and the kernel are the same; I did not prove it. **Shipping the copy is how the next low-bit campaigns give their owners the experts** (`lowbit_copy`; building the copy at start from BF16 weights stays a laboratory path for comparisons), and the next launch, which will run shipped copies again, measures the one-user speed a second time.
- *Different logits*: none.
- *Slower preparation*: no, 3 minutes shorter (the conversion costs 40 s and the transfer saves more than that).

## What it means

- **A node needs 2.4 times less to receive and to store**: 3.04 GB instead of 7.46, and starts in 6.6 seconds. The saving in time is 3 minutes of every campaign with a low-bit owner (a few cents here) and grows with the model.
- **The conversion is still done from BF16 on the coordinator**, which receives the whole BF16 model on its disk: for a model of about 30 billion parameters (about 61 GB) that is the next thing to change, a conversion expert by expert from the source files that never holds more than one expert in BF16.
- **The integrity chain holds**: every copy file is authenticated by the digest its catalog lists, the catalog by the manifest, and the structure of each copy is checked (lengths, shapes, bits, no non-finite scale) before it is used.

## Limits

Four nodes; the coordinator still holds the BF16 model; one setting (`4/5` plain); nothing scored (the files are the arrays that were built, and the logits equal PERF-147's); the speed comparison is with another launch; one launch. 22.9 minutes from the request of the stack to verified cleanup (compute, disks and endpoints at most USD0.50); billing not final, not an invoice. The credit gate counted only what cloud had not shown yet (USD79.69 shown, 27.08 not yet taken off, 52.61 against 10.02 needed for an envelope of USD5.01). Cleanup verified twice: the supervisor's record and a separate read of the account (no instance, volume or stack, temporary role absent).
