"""Targeted single-worker CUDA idle balancing probe. See README for the test builds."""
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

MIB = 1 << 20
signal = Path("ram.pressure")


def events(log):
    return [json.loads(s[12:]) for s in log.read_text().splitlines()
            if s.startswith("POLY_MEMORY ") and s.endswith("}")]


def wait_for(p, log, op, start=0, timeout=12):
    until = monotonic() + timeout
    while monotonic() < until and p.poll() is None:
        for row in events(log)[start:]:
            if row.get("operation") == op and row["phase"] == "balance_after":
                return row
        sleep(.05)
    raise RuntimeError(f"No {op} in {log}")


def request(p, case, seed):
    ids = [1000 + ((i * 7919 + seed * 139) % 19000) for i in range(512)]
    command = "GEN 32 temperature=0 " + ",".join(map(str, ids))
    out, times = [], []
    start = monotonic()
    print(command, file=p.stdin, flush=True)
    for line in p.stdout:
        if line.startswith("T "):
            times.append(monotonic())
            out.append(int(line.split()[1]))
        elif line.startswith("DONE "):
            d = line.split()
            assert int(d[8]) == 0 and int(d[14]) == len(ids), line
            assert int(d[1]) == len(out) and len(out) >= 2, line
            return dict(case=case, seed=seed, ids=out, read=len(ids), pp_ms=float(d[3]),
                        end=d[5], ttft_ms=round(1000*(times[0]-start), 2),
                        stream_ms=round(1000*(times[-1]-times[0]), 2),
                        total_ms=round(1000*(monotonic()-start), 2))
        elif line.startswith(("ERR", "BAD")):
            raise RuntimeError(line)
    raise RuntimeError("worker terminated")


def squeeze_gpu(p, log):
    # One external allocation. Never touch any other process or leave less than 1 GiB.
    cuda = ct.CDLL("libcudart.so.12")
    free, total, buf = ct.c_size_t(), ct.c_size_t(), ct.c_void_p()
    assert cuda.cudaMemGetInfo(ct.byref(free), ct.byref(total)) == 0
    size = max(0, free.value - 1280*MIB)
    if size:
        assert cuda.cudaMalloc(ct.byref(buf), ct.c_size_t(size)) == 0
    try:
        wait_for(p, log, "reduce_nano_cache")
        return size
    finally:
        if size:
            assert cuda.cudaFree(buf) == 0
        assert cuda.cudaDeviceReset() == 0


def run(model, version, tag):
    args = ["build/"+version, "--serve", "--model", Path("name").read_text().strip(),
            "--auto", "--deterministic", "--max-context", "4096"]
    if model == "muse":
        args += ["--eos-ids", "2147483647", "--no-grammar", "--prompt-cache", "0"]
    else:
        args += ["--no-echo-guard"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env["STRATA_POLY_MEMORY"] = "auto"
    if model == "muse" and tag.startswith("hybrid"):
        env["STRATA_MUSE_GPU_FFN_LAYERS"] = "31"
        env["STRATA_MUSE_CPU_FFN"] = "1"
    name = f"{model}-{tag}"
    log = Path(name+".stderr")
    rows = []
    signal.unlink(missing_ok=True)
    with log.open("xb") as err, Path(name+".jsonl").open("x") as stats:
        p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=err, env=env, text=True)
        try:
            for line in p.stdout:
                if line.startswith("READY "):
                    break
            else:
                raise RuntimeError(log.read_text()[-900:])

            def record(case, seed):
                row = request(p, case, seed)
                print(json.dumps(row), file=stats, flush=True)
                print(name, case, len(row["ids"]), row["ttft_ms"], row["total_ms"], flush=True)
                rows.append(row)

            for i in range(4):
                record("warm" if not i else "fresh", i)
            if version != "base":
                signal.touch()
                if model == "muse" and not tag.startswith("hybrid"):
                    sleep(2)
                    assert not signal.exists() and not any(e.get("operation") == "reduce_muse_tiles" for e in events(log))
                elif model == "muse":
                    wait_for(p, log, "advise_muse_pages")
                    signal.touch()
                    wait_for(p, log, "reduce_muse_tiles")
                    record("trimmed", 2)
                    wait_for(p, log, "recover_muse_tiles")
                else:
                    wait_for(p, log, "advise_nano_pages")
                    print("External CUDA allocation", squeeze_gpu(p, log), flush=True)
                    record("trimmed", 2)
                    wait_for(p, log, "recover_nano_cache")
                if model != "muse" or tag.startswith("hybrid"):
                    record("restored", 2)
            print("QUIT", file=p.stdin, flush=True)
            assert p.wait(timeout=60) == 0
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            signal.unlink(missing_ok=True)
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    run(*sys.argv[1:])
