"""Measure the native Windows CUDA worker. Run in a fresh directory with one idle GPU."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess as sp
import sys
import time

M = 1 << 20
exe = Path("build/strata-poly.exe")


def vocab(model):
    # Same longest-piece encoding as the Qwen4 PCIe study. ASCII source only.
    with model.open("rb") as f:
        def number(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return f.read(number("Q")).decode("utf8", "replace")

        def skip(t):
            if t == 8:
                f.seek(number("Q"), 1)
            elif t == 9:
                k, m = number("I"), number("Q")
                for _ in range(m):
                    skip(k)
            else:
                f.seek([1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][t], 1)

        f.seek(16)
        for _ in range(number("Q")):
            key, t = string(), number("I")
            if key == "tokenizer.ggml.tokens":
                assert t == 9 and number("I") == 8
                return {string(): i for i in range(number("Q"))}
            skip(t)
    raise ValueError("Missing GGUF vocabulary")


def prompts(model):
    tokens = vocab(model)

    def encode(s):
        s = s.replace(" ", "\u0120").replace("\n", "\u010a")
        out = []
        while s:
            k = min(16, len(s))
            while k and s[:k] not in tokens:
                k -= 1
            if not k:
                raise ValueError(s[:15])
            out.append(tokens[s[:k]])
            s = s[k:]
        return out

    messages = []
    for case in range(7):
        start = encode(f"{case}. Review this Python audit log and identify the failures.\n")
        data = []
        for i in range(100 * case, 100 * case + 50):
            data += encode(
                f"File {i}.py, test case {i % 23}:\n"
                f"def get_active_{i}(records, minimum={i % 37}):\n"
                f"    return [r.name for r in records if r.enabled and r.count >= minimum]\n"
                f"Expected {i % 17} items, observed {i % 13} items.\n"
            )
        end = encode("\nExplain each failing test in detail and propose fixes with Python examples.\n1.")
        ids = start + data[:1024 - len(start) - len(end)] + end
        assert len(ids) == 1024
        messages.append(ids)
    assert len({ids[0] for ids in messages}) == len(messages)
    return messages


def card():
    line = sp.check_output([
        "nvidia-smi", "--query-gpu=memory.free,temperature.gpu",
        "--format=csv,noheader,nounits", "-i", "0"
    ])
    free, temperature = line.split(b",")
    return int(free), float(temperature)


def hold():
    # Independent process holds memory without running more kernels during GEN.
    dll = next(path for root in os.get_exec_path()
               if (path := Path(root) / "cudart64_13.dll").is_file())
    lib = ct.WinDLL(str(dll.resolve()))
    ptr = ct.c_void_p()
    free, total = ct.c_size_t(), ct.c_size_t()
    assert lib.cudaMemGetInfo(ct.byref(free), ct.byref(total)) == 0
    size = 320 * M
    if min(free.value, card()[0] * M) - size < 250 * M:
        raise RuntimeError("Not enough free VRAM for the competing allocation")
    assert lib.cudaMalloc(ct.byref(ptr), ct.c_size_t(size)) == 0
    try:
        assert lib.cudaMemset(ptr, 0, ct.c_size_t(size)) == 0
        assert lib.cudaDeviceSynchronize() == 0
        print("HELD", flush=True)
        sys.stdin.readline()
    finally:
        lib.cudaFree(ptr)
        lib.cudaDeviceReset()


def run(model, batch, family, regime, pair, mode):
    tag = f"{family}-{regime}-{pair}-{mode}"
    cmd = [str(exe), "--serve", "--model", str(model), "--max-context", "4096",
           "--eos-ids", "2147483647", "--no-grammar"]
    cmd += ["--auto"] if family == "muse" else ["--ple-io", "mmap"]
    if regime == "plain":
        cmd += ["--no-draft", "--window", "1", "--lookup", "0"]
    if regime == "ram":
        cmd += ["--conversation-cache-min-free-mib", "65536"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    # Newer workers balance silently when the variable is absent.
    env["STRATA_POLY_MEMORY"] = mode
    log = Path(tag + ".log")
    rows = []
    info = {}
    print("Starting", tag, flush=True)
    with log.open("xb") as err:
        t0 = time.perf_counter()
        p = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=err, env=env, text=True)
        try:
            for line in p.stdout:
                if line.startswith("INFO "):
                    info.update(x.split("=", 1) for x in line.split() if "=" in x)
                if line.startswith("READY "):
                    break
            else:
                raise RuntimeError(log.read_text(errors="replace")[-600:])
            ready = round(1000 * (time.perf_counter() - t0), 1)

            def request(stage, case):
                ids = batch[case]
                data = "GEN 64 temperature=0 " + ",".join(map(str, ids)) + "\n"
                out, stamps = [], []
                begin = time.perf_counter()
                p.stdin.write(data)
                p.stdin.flush()
                for s in p.stdout:
                    if s.startswith("T "):
                        stamps.append(time.perf_counter())
                        out.append(int(s.split()[1]))
                    elif s.startswith("DONE "):
                        finish = time.perf_counter()
                        d = s.split()
                        break
                    elif s.startswith(("BAD", "ERR")):
                        raise RuntimeError(s)
                else:
                    raise RuntimeError(log.read_text(errors="replace")[-600:])
                assert len(out) == int(d[1]) == 64 and d[5] == "length", d
                assert int(d[8]) == 0 and int(d[2]) == int(d[14]) == 1024, d
                row = dict(model=family, pair=pair, mode=mode, stage=stage, case=case,
                           read=int(d[14]), produced=len(out), reused=int(d[8]),
                           pp_ms=float(d[3]), decode_ms=float(d[4]),
                           ttft_ms=round(1000 * (stamps[0] - begin), 2),
                           stream_ms=round(1000 * (stamps[-1] - stamps[0]), 2),
                           wall_ms=round(1000 * (finish - begin), 2),
                           accepted=int(d[6]), offered=int(d[7]), hits=int(d[9]), lookups=int(d[10]),
                           output=hashlib.sha256(bytes(str(out), "ascii")).hexdigest())
                if regime == "plain":
                    assert row["offered"] == 0
                rows.append(row)
                print(tag, stage, case, row["pp_ms"], row["decode_ms"], row["ttft_ms"], flush=True)

            request("warmup", 0)
            free, temp = card()
            for case in (1, 2, 3):
                request(regime, case)
            held_free = None
            if family == "qwen":
                with sp.Popen([sys.executable, __file__, "hold"], text=True,
                              stdin=sp.PIPE, stdout=sp.PIPE) as holder:
                    try:
                        if holder.stdout.readline().strip() != "HELD":
                            raise RuntimeError("Competing allocation failed")
                        time.sleep(2.2)
                        held_free, _ = card()
                        for case in (4, 5, 6):
                            request("plain-vram" if regime == "plain" else "vram", case)
                    finally:
                        holder.stdin.close()
                assert not holder.returncode
            print("QUIT", file=p.stdin, flush=True)
            assert p.wait(timeout=45) == 0
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()

    events = []
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("POLY_MEMORY "):
            s = json.loads(line[12:])
            assert mode == s["mode"] == "auto" and not s["incomplete"]
            events.append({k: s[k] for k in (
                "phase", "operation", "gpu_free", "gpu_arena", "gpu_kv", "gpu_experts",
                "process_rss", "ram_available", "chat_parked") if k in s})
    assert bool(events) == (mode == "auto")
    return dict(tag=tag, ready_ms=ready, slots=info.get("expert_slots"), start_free_mib=free,
                temp_c=temp, held_free_mib=held_free, events=events, requests=rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    if sys.argv[1] == "hold":
        hold()
    else:
        family, regime = sys.argv[1:]
        model = Path(os.environ[family.upper() + "_GGUF"])
        batch = prompts(model)
        for pair, order in enumerate([("off", "auto"), ("auto", "off")], 1):
            for mode in order:
                dest = Path(f"{family}-{regime}-{pair}-{mode}.json")
                if dest.exists():
                    continue
                result = run(model, batch, family, regime, pair, mode)
                dest.write_text(json.dumps(result, indent=2) + "\n")
                time.sleep(2)
