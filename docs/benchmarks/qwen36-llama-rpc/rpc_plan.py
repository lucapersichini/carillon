"""THE PLAN OF THE RPC COMPARISON (2026-12-10): Qwen3.6-35B-A3B split across sixteen small machines with llama.cpp's own RPC backend, on the SAME machines and the SAME emulated link as the ring of 16 (PERF-307, 321, 335, 359, 365),
to find out whether llama.cpp's way of using several machines is faster or slower than the ring. Own constants (the ring kit's plan.py and the single-VM kit's llama_plan.py are untouched; this module reads the latter).

One launch: sixteen On-Demand m7a.xlarge (4 vCPU Zen 4 without SMT, 16 GiB), the stack's `inference` kind with its download function (the stack allows `full_checkpoint_download` for that kind with a disk of 160 to 256 GiB), node 0 is the
head: it holds the GGUF on its disk and runs llama-server, which sends the layers to the `ggml-rpc-server` of every node (its own included) over TCP. Python 3.9 syntax only in what runs on the node (rpc_jobs.py, rpc_measure.py)."""
import llama_plan as base

# ---- the machines (the ring's own: PERF-359/365 ran on sixteen m7a.xlarge, emulated 1 Gbit/s)
NODES = 16
INSTANCE = 'm7a.xlarge'
VCPUS = 4
MEMORY_MIB = 16384
RATE_CEILING = '0.25'                    # USD an hour a node (the ring kit's own ceiling for this type; quote 0.2318 in us-east-1 on 2026-12-02)
ROOT_GIB = 160                           # the stack's rule for a named large checkpoint (every node gets the same disk: only node 0 fills it)
ROOT_THROUGHPUT_MIBPS = 400              # gp3: 125 included; node 0 writes the 20 GB file and reads it again for the upload to the servers
CLEANUP_ALLOWANCE_MINUTES = base.CLEANUP_ALLOWANCE_MINUTES
OTHER_COST_RESERVE_USD = base.OTHER_COST_RESERVE_USD
BUDGET_USD = '20.00'

# ---- the lease (minutes): stack and SSM 8, programs on 16 nodes 6, checks and link test 6, smoke on the tiny model across the 16 machines 10, GGUF through the stack's function 15, prepare 6, measurement 45, collection 8, margin 6
LEASE_MINUTES = 110
MEASURE_MINUTES = 45
STAGE_MINUTES = 6
SMOKE_MINUTES = 10
DOWNLOAD_MINUTES = 15
PREPARE_MINUTES = 6
COLLECT_MINUTES = base.COLLECT_MINUTES
POLL_SECONDS = 60

# ---- the model files (ggml-org's GGUFs, the manifest of the single-VM kit): the 4-bit model and the model's own draft head (8-bit: the better of the two the single-VM kit has)
SOURCES = base.SOURCES
MODEL_FILE = 'Qwen3.6-35B-A3B-Q4_K_M.gguf'
DRAFT_FILE = 'mtp-Qwen3.6-35B-A3B-Q8_0.gguf'
FILES = [MODEL_FILE, DRAFT_FILE]
DOWNLOAD_WORKERS = base.DOWNLOAD_WORKERS
SPEC_N_MAX = 3

# ---- the network: the security group of the stack lets the nodes of the stack talk TCP on 17881 and 17882 only (and UDP 17881, 17891-17896): the RPC servers listen on 17881, the link test on 17882
RPC_PORT = 17881
RPC_SERVERS = NODES - 1                   # llama.cpp v1.1.1 ABORTS with 16 RPC servers (launch 2, then reproduced on the laptop: 15 work, 16 abort, same tiny model; PERF-404): nodes 1..15 serve, node 0 is the head and computes the first layers itself
HEAD_NGL = 38                             # layers offloaded to the servers: ngl 38 counts the output layer: the output layer and layers 3..39 (38 pieces) go to the 15 servers, layers 0-2 and the embeddings stay on the head (seen on the tiny model: ngl 3 of 4 layers -> output + 2 layers offloaded)
TINY_NGL = 3                              # the same shape on the tiny model (4 layers): the head keeps two, the servers get two
NETTEST_PORT = 17882
RPC_THREADS = 4                          # a server's threads: the machine's four cores
RPC_UNIT = 'mesh-moe-rpc'
RPC_MEMORY_GIB = 10                      # a server holds about 1.3 GB of the model plus the KV and the recurrent state of its layers; the head also runs llama-server
MEASURE_MEMORY_GIB = 6                   # llama-server on the head: its compute buffers, the mmap of the file is page cache and is given back when needed
LINK_MBIT = 1000                         # the ring's emulated link: 1000 Mbit/s, MTU 1500 (scenario `link`), here a token bucket on each node's own interface
LINK_MTU = 1500
LINK_BURST_KB = 512
LINK_LATENCY_MS = 20                     # the token bucket's queue limit, not an added delay
NETTEST_SECONDS = 6
SERVER_START_SECONDS = 1800              # llama-server's first start sends 19 GB through the head's 1 Gbit/s link (about 3 minutes if the link is the only limit)

# ---- what the measurement runs (rpc_measure.py): the ring's own prompts (llama_inputs.json), greedy
CTX_SINGLE = base.CTX_SINGLE             # 20,480: one user, the 16,000-token read and its 128 tokens
CTX_USERS = base.CTX_USERS               # 8 slots of 1,024
CHAT_TOKENS = base.CHAT_TOKENS
CODING_PROMPTS = 4                       # the ring and the single machines took 20 prompts of 1,024 tokens; at the speeds expected here that would take an hour: the first 4 of the same order, 256 tokens each
CODING_TOKENS = 256
READ_SIZES = (4000, 16000)
USERS_TOKENS = base.CHAT_TOKENS

# ---- the node's folders (llama_jobs.py's own: the shared files are reused as they are)
UNIT = base.UNIT                         # the measurement's unit (llama_jobs.status/upload read it)
ROOT = base.ROOT
WORK = base.WORK
TOOLS = ['llama-server', 'llama-bench', 'ggml-rpc-server']
BIN_DIR = base.BIN_DIR
FLAVOR = 'znver4-rpc'                    # llama-bin/llama-znver4-rpc/ (llama_build.sh with RPC=1)
LOCAL_FLAVOR = 'local-rpc'               # the same source and options with -march=native, to rehearse on this laptop


def files_for():
    return list(FILES)


def sum_bytes():
    return sum(base.FILES[f][0] for f in FILES)
