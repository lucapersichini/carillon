"""The pilot configuration of the RPC launch and the specs the node's jobs take (one place: rpc_readiness.py, rpc_run.py and rpc_rehearse.py all use it). Run from the repository root."""
import json
from pathlib import Path

import llama_plan as base
import rpc_plan as plan

BASE = Path('.local-lab/resident-peers-10/config.json')    # account, region, AZ, CloudFormation role, unit prices of the earlier campaigns (never copied into a file of this kit)


def pilot_config():
    """Sixteen On-Demand m7a.xlarge, the stack's `inference` kind with its download function and the single-VM kit's sources manifest (the GGUFs in ranges of 2 GiB; llama_stack.py swaps in the range-capable function)."""
    c = json.loads(BASE.read_text())
    c.update(campaign_kind='inference', nodes=plan.NODES, instance_type=plan.INSTANCE, root_gib=plan.ROOT_GIB, root_throughput_mibps=plan.ROOT_THROUGHPUT_MIBPS, gp3_throughput_usd_per_mibps_month='0.04',
             duration_minutes=plan.LEASE_MINUTES, cleanup_allowance_minutes=plan.CLEANUP_ALLOWANCE_MINUTES, full_checkpoint_download=True, full_checkpoint_sources=plan.SOURCES, budget_usd=plan.BUDGET_USD,
             purchase_option='on-demand', on_demand_usd_per_instance_hour=plan.RATE_CEILING, max_spot_usd_per_instance_hour=None, other_cost_reserve_usd=plan.OTHER_COST_RESERVE_USD)
    return c


def redacted(c):
    """The configuration as the kit writes it into its own files: no account id and no role ARN."""
    return dict(c, account_id='<from the base config>', cloudformation_role_arn='<from the base config>')


def manifest_indices(manifest):
    """The indices, in the manifest the download function holds, of the entries the run needs (the function is asked for one index at a time)."""
    wanted = set(plan.files_for())
    return [(i, f) for i, f in enumerate(manifest['files']) if f.get('file', f['name']) in wanted]


def servers(hosts):
    return ['%s:%d' % (h, plan.RPC_PORT) for h in hosts]


def measure_spec(hosts, rehearse=False):
    """What rpc_measure.py is told (the node's job fills in the paths): the servers, the model files by name, the limits of each step. `hosts` are the private addresses of the SERVER nodes (1..15: llama.cpp takes at most 15 RPC servers); in the rehearsal the tiny model."""
    model = 'tiny-Q8_0.gguf' if rehearse else plan.MODEL_FILE
    draft = 'tiny-mtp-Q8_0.gguf' if rehearse else plan.DRAFT_FILE
    limits = dict(chat_tokens=plan.CHAT_TOKENS, coding_prompts=plan.CODING_PROMPTS, coding_tokens=plan.CODING_TOKENS, read_sizes=list(plan.READ_SIZES), read_reps={'4000': 1, '16000': 1}, users_reps=1,
                  users_tokens=plan.USERS_TOKENS, ctx_single=plan.CTX_SINGLE, ctx_users=plan.CTX_USERS)
    if rehearse:
        limits.update(chat_tokens=16, coding_prompts=1, coding_tokens=24, read_sizes=[4000], read_reps={'4000': 1}, users_tokens=16, ctx_single=20480, ctx_users=8192)
    return dict(target='rpc16', libs=['llama'], tools={'llama': plan.TOOLS}, models=[dict(file=model, quant='Q4_K_M')], drafts=dict(mtp_q8=draft, mtp_q4=None, dflash=None), servers=servers(hosts), ngl=plan.TINY_NGL if rehearse else plan.HEAD_NGL, threads=plan.RPC_THREADS,
                spec_n_max=plan.SPEC_N_MAX, port=base.SERVER_PORT, limits=limits, server_start_seconds=120 if rehearse else plan.SERVER_START_SECONDS, ctx_single=limits['ctx_single'], rehearse=bool(rehearse))


def start_spec(name, hosts, unit_minutes):
    return dict(command='rpc-start', name=name, minutes=unit_minutes, memory_gib=plan.MEASURE_MEMORY_GIB, measure=measure_spec(hosts))


def smoke_spec(hosts, minutes=plan.SMOKE_MINUTES):
    return dict(command='rpc-smoke', name='smoke-rpc', minutes=minutes, measure=measure_spec(hosts, rehearse=True))


def verify_spec(files, cpu_flags):
    return dict(command='rpc-verify', files=files, cpu_flags=cpu_flags, libs=['llama'])


def prepare_spec():
    return dict(command='rpc-prepare', sources=plan.SOURCES, files=plan.files_for(), workers=6)


def net_spec():
    return dict(command='rpc-net', rate_mbit=plan.LINK_MBIT, mtu=plan.LINK_MTU, burst_kb=plan.LINK_BURST_KB, latency_ms=plan.LINK_LATENCY_MS)


def serve_spec(minutes):
    return dict(command='rpc-serve', port=plan.RPC_PORT, threads=plan.RPC_THREADS, memory_gib=plan.RPC_MEMORY_GIB, minutes=minutes)
