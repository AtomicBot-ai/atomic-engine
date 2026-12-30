"""Translate the verified R2 launcher contract for the native CUDA executable."""
from __future__ import annotations

import os
from pathlib import Path

from . import ds41_setup, retired

_ENABLED = """DRAFT_CACHE DRAFT_PROFILE EXPERT_RAM_TRACE EXPERT_TRACE GPU_BATCH
HYBRID HYBRID_DOWN HYBRID_GU HYBRID_GU_HOT IQ1M IQ2 KEEP_DECODE LONG
MATCH_DECODE PERSIST PREFILL_WIDE RD09_ORDERED RD10_LIGHT RD11_INPUT_GUARD
RD12_REPLAY TRANSFER_TRACE VRAM_TRACE AUTO_MEMORY SCHEDULE
DRAFT_TWO LEAN DRAFT_FAST MARKOV_PREFIX NEW_GPU NEW_PROMPT PARALLEL_ENGRAM
PARALLEL_HEAD GROUP_OUTPUT PAIR_QKV JOIN ROUTE_SYNC SHORT_ATTN MIX_BLOCKS
PREFER_RESIDENT BATCH_RESIDENT""".split()


def launch(exe: Path, args: list[str], env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """Called after validate_windows checks the EXE and its adjacent prior on every spawn."""
    opts = retired.ds41_options(args)
    if opts is None:
        raise ValueError("Invalid DS41 R2 launcher arguments")
    if any(k.upper().startswith("STRATA_POLY_DS41") or k.upper() == "MICRO_V2_CUTOFF" for k in env):
        raise ValueError("Clear inherited DS41 overrides before starting the Windows profile")
    for path in (args[1], args[3]):
        if not Path(path).is_file():
            raise ValueError(f"Missing DS41 R2 weight file {path}")
    available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    workers = int(opts.get("--expert-threads", min(16, available)))
    if workers > available:
        raise ValueError("Expert threads exceed the available processor count")
    mode = opts.get("--mode", "auto")
    if mode == "auto":
        mode = "b40" if "--micro" in opts else "full"
    values = dict.fromkeys(_ENABLED, "1")
    values.update(ATTN_STREAM="0", DENSE="q4_0", EXPERT_THREADS=str(workers),
                  EXPERT_TILES="0", HYBRID_AHEAD="0", HYBRID_TRIPLES="0",
                  PREFILL_PAGES="slices", PREFILL_RELEASE="0", P_MIN="0.6",
                  RD11_TRIM="0", RD12_REUSE="2", TRUNK="q5_k", DSPARK=args[3],
                  PRELOAD_PROFILE=str(exe.with_name("prior-all.bin")))
    if mode == "full":
        values["FULL_SIX"] = "1"
    else:
        ds41_setup.check_micro(Path(opts["--micro"]))
        values.update(MICRO_HEAD=opts["--micro"], MICRO_CAP=mode[1:], MICRO_PHASE="both", MICRO_COST="0")
    if mode == "b40" and "--no-dynamic-cache" not in opts:
        values.update(VERIFY_SWAP="1", VERIFY_SWAP_EVERY="32", VERIFY_SWAP_MAX="16", VERIFY_SWAP_TOTAL="256")
    child = env.copy()
    child.setdefault("STRATA_B6_MMVQ_ROWS", "2")
    child.setdefault("STRATA_POLY_CPU_SPIN_US", "2500")
    # The predictor and the full-six control both require an unfiltered top six.
    child["STRATA_ROUTE_TAIL_SKIP"] = "0"
    child["STRATA_POLY_DS41"] = "1"
    child.update({"STRATA_POLY_DS41_" + k: v for k, v in values.items()})
    native = [
        "--model", args[1], "--serve", "--max-context", "8192", "--no-graphs",
        "--threads", str(workers), "--window", "6", "--no-gpu-experts", "--no-pool-uncached",
        "--vram-reserve-mib", "1024", "--prompt-batch", "64", "--stage-mib", "40",
        "--stage-read-mib", "0", "--conversation-cache-mib", "0", "--prompt-cache", "0",
        "--no-radix-prefix", "--lookup", "0",
    ]
    return native, child
