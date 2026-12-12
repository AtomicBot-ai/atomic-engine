"""Single-sequence CUDA graph replay and Metal Qwen35 packed session checks on small synthetic GGUFs."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def snapshot(path, count, hot_q8=False):
    # Skip the per-session metadata and the outer file checksum. Keep the entire
    # native pool including page tables, decode counters and its own checksum.
    data = path.read_bytes()
    start = data.index(b"BASINKV2" if hot_q8 else b"BASINKV1")
    require(struct.unpack_from("<Q", data, start + 20 * 8)[0] == count, "stale archive length")
    return hashlib.sha256(data[start:-8]).hexdigest()


def run(engine, model, index, mode, folder, hot_q8=False, paged=False):
    cmd = [engine, "--model", model, "--serve", "--max-context", "1024", "--prompt-batch", "32",
           "--no-draft", "--kv", "fp16", "--threads", "4", "--vram-reserve-mib", "1536",
           "--expert-swaps", "0", "--basinkv-index", index, "--basinkv-resident", "256",
           "--basinkv-cap", "4", "--basinkv-kv-quant", "int8", "--conversation-cache-mib", "0",
           "--stage-mib", "8"]
    env = os.environ.copy()
    env.pop("STRATA_POLY_RECORD_FAIL", None)
    if mode == "metal":
        cmd.append("--no-graphs")
        if paged:
            cmd.append("--basinkv-paged")
        if hot_q8:
            cmd += ["--basinkv-hot-quant", "q8_0"]
        if index == "sphere":
            cmd[cmd.index("--basinkv-kv-quant") + 1] = "wht_int4"
    elif mode == "direct":
        cmd.append("--no-graphs")
    elif mode == "fallback":
        env["STRATA_POLY_RECORD_FAIL"] = "1"

    log = folder / (mode + ".log")
    with log.open("w") as err, subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                               stderr=err, env=env, text=True) as proc:
        def reply(command, end):
            if command:
                print(command, file=proc.stdin, flush=True)
            lines = []
            for line in proc.stdout:
                fields = line.split()
                if not fields:
                    continue
                lines.append(fields)
                if fields[0] == end:
                    return lines
                if fields[0] in ("ERR", "FATAL", "SERR"):
                    raise RuntimeError(line)
            raise RuntimeError("unexpected worker exit")

        def generate(ids, n, expected):
            rows = reply(f"GEN {n} temperature=0 turn_at=-1 " + ",".join(map(str, ids)), "DONE")
            reuse = int(next(row[1] for row in rows if row[0] == "RESUME"))
            result = [int(row[1]) for row in rows if row[0] == "T"]
            require(reuse == expected and len(result) == n, (reuse, expected, result))
            return result

        def save(tag):
            path = folder / (mode + tag + ".bin")
            count = int(reply("SAVE " + str(path), "SAVED")[-1][1])
            return path, count, snapshot(path, count, hot_q8)

        try:
            reply(None, "READY")
            # Cross the hot window on replay, then append a multi-token turn
            # while the last archive block is still open.
            prompt = [(13 * i + i // 5 + 7) % 63 + 1 for i in range(247)]
            first = generate(prompt, 32, 0)
            path, saved, digest = save("first")
            require(saved == len(prompt) + len(first) - 1, saved)
            follow = prompt + first + [2, 4, 36, 37, 8, 11, 45]
            answer = generate(follow, 24, saved)
            _, count, final = save("second")
            require(count == len(follow) + len(answer) - 1, count)
            if mode == "metal":
                # A late checksum failure must leave the current conversation intact.
                bad = folder / "damaged.bin"
                data = bytearray(path.read_bytes())
                data[-17] ^= 1
                bad.write_bytes(data)
                err = reply("RESTORE " + str(bad), "SERR")[-1]
                require("invalid" in " ".join(err).lower(), err)
                require(save("preserved")[1:] == (count, final), "damaged restore replaced live KV")
            # Restore over a live worker, including graphs recorded against the old CUDA pool.
            require(int(reply("RESTORE " + str(path), "RESTORED")[-1][1]) == saved, "restore length")
            require(generate(follow, 24, saved) == answer, "changed continuation after restore")
            require(save("again")[1:] == (count, final), "changed archive after restore")
        finally:
            if proc.poll() is None:
                print("QUIT", file=proc.stdin, flush=True)
                proc.stdin.close()
                proc.wait(timeout=30)
            trace = log.read_text(errors="replace")
            print(trace[-2500:], flush=True)
    require(proc.returncode == 0, proc.returncode)
    if mode == "metal":
        require(("Qwen35 BasinKV: paged blocks=" in trace) == paged, "wrong cold storage mode")
        hot = "q8_0" if hot_q8 else "fp16"
        require("Qwen35 BasinKV: hot=" + hot + " " in trace, "requested hot format not active")
    if mode == "graph":
        dropped = re.search(r"recordings: dropped (\d+)", trace)
        require(dropped and int(dropped[1]) >= 2, "no layer recordings retired on restore")
    return dict(first=first, answer=answer, before=digest, after=final)


def check_graphs(engine, model, index, idle=lambda: None):
    with tempfile.TemporaryDirectory() as tmp:
        results = {}
        for mode in ("direct", "graph", "fallback"):
            idle()
            results[mode] = run(engine, model, index, mode, Path(tmp))
            print(mode, results[mode], flush=True)
            require(results[mode] == results["direct"], mode + " disagrees with --no-graphs")
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--index", choices=("quest", "sphere"), default="quest")
    parser.add_argument("--metal", action="store_true", help="check Metal qwen35moe without CUDA graphs")
    parser.add_argument("--paged", action="store_true", help="use a paged Metal cold archive")
    parser.add_argument("--hot-q8", action="store_true", help="use Metal Q8_0 resident rows and native v2 snapshots")
    args = parser.parse_args()
    if args.paged and not args.metal:
        parser.error("--paged requires --metal")
    if args.hot_q8 and not args.metal:
        parser.error("--hot-q8 requires --metal")
    if args.metal:
        with tempfile.TemporaryDirectory() as tmp:
            print(run(args.engine, args.model, args.index, "metal", Path(tmp), args.hot_q8, args.paged))
    else:
        check_graphs(args.engine, args.model, args.index)
