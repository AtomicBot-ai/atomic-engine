#!/usr/bin/env python3
"""Run the native DS41 1214 R2 package over stdin/stdout (Linux CUDA)."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

LIB = Path(__file__).resolve().parent / "libexec"
PREFIX = "STRATA_POLY_DS41_"
HEAD = "59d18299467d1a79f02b4c857a66101bbc2be816a7cee8ab4191d318d0196934"
PRIOR = "9206421685d20b53e39ec57721ceb581370a9f6119f9dd1e504efbea1542d48c"
TUNED = """DRAFT_TWO LEAN QUICK_GPU DRAFT_FAST MARKOV_PREFIX
PREFAULT NEW_GPU NEW_PROMPT SPARSE_ENGRAM PARALLEL_ENGRAM PARALLEL_HEAD
GROUP_OUTPUT PAIR_QKV JOIN ROUTE_SYNC SHORT_ATTN MIX_BLOCKS PREFER_RESIDENT
BATCH_RESIDENT SKIP_VERIFY_SAMPLES R2_DEVICE_ACT""".split()


def pinned(path, size, sha):
    return path.stat().st_size == size and hashlib.sha256(path.read_bytes()).hexdigest() == sha


def select(mode, micro, cache):
    if mode == "auto":
        mode = "b40" if micro is not None else "full"
    if mode != "full":
        if micro is None or not pinned(micro, 583356, HEAD):
            raise ValueError("Expected the calibrated DS41MH01 MICRO 1214 head (59d18299467d)")
    if cache is None:
        cache = mode == "b40"
    return mode, cache


def plan(args, profile, available):
    mode, cache = select(args.mode, args.micro, args.dynamic_cache)
    workers = min(16, available) if args.expert_threads is None else args.expert_threads
    if not 1 <= workers <= min(64, available):
        raise ValueError("Expert threads outside CPU affinity or 1..64")
    for path in (args.model, args.draft, args.preload_profile):
        if not path.is_file():
            raise ValueError(f"Missing file {path}")
    if args.preload_profile == LIB / "prior-all.bin" and not pinned(args.preload_profile, 61440, PRIOR):
        raise ValueError("Incorrect bundled preload profile")
    head = args.micro.resolve() if mode != "full" else None
    _, opts, env = profile(None, args.draft.resolve(), head, args.preload_profile)
    opts[opts.index("--model") + 1] = str(args.model.resolve())
    opts[opts.index("--threads") + 1] = str(workers)
    opts.extend(["--pin-workers", "auto"])
    env.update({PREFIX + k: "1" for k in TUNED})
    env[PREFIX + "EXPERT_THREADS"] = str(workers)
    env[PREFIX + "P_MIN"] = "0.6"
    env[PREFIX + "HYBRID_AHEAD"] = "0"
    env.pop(PREFIX + "EXPERT_PAGES", None)
    if mode == "full":
        for key in ("MICRO_HEAD", "MICRO_CAP", "MICRO_PHASE", "MICRO_COST"):
            env.pop(PREFIX + key, None)
        env[PREFIX + "FULL_SIX"] = "1"
    else:
        env[PREFIX + "MICRO_CAP"] = mode[1:]
        env[PREFIX + "MICRO_PHASE"] = "both"
    if cache:
        env.update({PREFIX + "VERIFY_SWAP" + k: v for k, v in
                    (("", "1"), ("_EVERY", "32"), ("_MAX", "16"), ("_TOTAL", "256"))})
    return mode, cache, opts, env


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", type=Path, required=True, help="first 1214 IQ2_XXS GGUF shard")
    parser.add_argument("--draft", type=Path, required=True, help="1214 DSpark GGUF")
    parser.add_argument("--micro", type=Path, help="optional original Predictor1214 head")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mode", choices=("auto","full","b35","b40"), default="auto",
                       help="auto selects B40 with --micro, otherwise all six routes")
    group.add_argument("--full-six", dest="mode", action="store_const", const="full")
    parser.add_argument("--dynamic-cache", action=argparse.BooleanOptionalAction,
                        help="swap resident experts within a request (default on for B40)")
    parser.add_argument("--expert-threads", type=int)
    parser.add_argument("--preload-profile", type=Path, default=LIB/"prior-all.bin")
    args = parser.parse_args()
    if sys.platform != "linux" or not hasattr(os, "sched_getaffinity"):
        parser.error("This research package requires the Linux CUDA R2 backend")
    if any(k.startswith("STRATA_POLY_DS41") or k == "MICRO_V2_CUTOFF" for k in os.environ):
        parser.error("Clear inherited DS41 overrides and use the explicit profile flags")
    sys.path.insert(0, str(LIB))
    sys.dont_write_bytecode = True
    from r2_profile import launch

    try:
        mode, swap, opts, config = plan(args, launch, len(os.sched_getaffinity(0)))
    except (OSError, ValueError) as e:
        parser.error(str(e))
    env = dict(os.environ)
    env.setdefault("STRATA_B6_MMVQ_ROWS", "2")
    env.setdefault("STRATA_POLY_CPU_SPIN_US", "2500")
    env.update(config)
    print(f"DS41_AUTO mode={mode} verify_swap={int(swap)} threads={config[PREFIX+'EXPERT_THREADS']}",
          file=sys.stderr, flush=True)
    exe = str(LIB / "strata-poly")
    os.execve(exe, [exe, *opts], env)


if __name__ == "__main__":
    main()
