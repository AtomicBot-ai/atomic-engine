"""Compare the previous and current deterministic workers on a single card."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter as now

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-29-memory-speed"))
from measure import prompts

def cases(batch, current, trial):
    # The repeated input is timed separately from the fresh requests.
    for i in range(4):
        yield f"p{i}", batch[i], 0
    yield "repeat", batch[3], 1023 if current else 0
    if not current:
        return
    # Same length and prefix, different final ID. Compare against a cold
    # pass on the other launch. A shorter prior tail cannot serve an extension.
    last = batch[3][:-1] + [batch[0][0]]
    if trial == 2:
        yield "gap", batch[1], 0
    yield "last", last, 1023 if trial == 1 else 0
    full = batch[3] + batch[4] + batch[5][:256]
    branch = full[:2128] + batch[6][:176]
    # Reverse the branches to measure each once cold and once warm.
    pair = [("full", full), ("branch", branch)]
    if trial == 2:
        pair.reverse()
    for i, (name, ids) in enumerate(pair):
        yield name, ids, 2048 if i else 0


def run(model, batch, mode, trial):
    name = f"{mode}-{trial}"
    current = mode == "current"
    exe = "build/strata-poly.exe" if current else "build/baseline.exe"
    cmd = [exe, "--serve", "--model", str(model),
           "--max-context", "4096", "--eos-ids", "2147483647", "--no-grammar",
           "--ple-io", "mmap", "--deterministic"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    log = Path(name + ".log")
    print(name, flush=True)
    with log.open("xb") as err:
        start = now()
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=err, text=True, env=env)
        info = {}
        rows = []
        try:
            for line in p.stdout:
                if line.startswith("INFO "):
                    info.update(x.split("=", 1) for x in line.split() if "=" in x)
                if line.startswith("READY "):
                    break
            else:
                raise RuntimeError(log.read_text(errors="replace")[-1200:])
            ready = round(1000 * (now() - start), 2)
            assert info.get("deterministic") == "1"
            for case, prompt, reuse in cases(batch, current, trial):
                req = "GEN 64 temperature=0 " + ",".join(map(str, prompt))
                ids, stamps = [], []
                begin = now()
                print(req, file=p.stdin, flush=True)
                for line in p.stdout:
                    if line.startswith("T "):
                        stamps.append(now())
                        ids.append(int(line.split()[1]))
                    elif line.startswith("DONE "):
                        done = now()
                        d = line.split()
                        break
                    elif line.startswith(("BAD", "ERR")):
                        raise RuntimeError(line)
                else:
                    raise RuntimeError(log.read_text(errors="replace")[-1200:])
                assert len(ids) == int(d[1]) == 64 and int(d[2]) == len(prompt) and d[5] == "length", d
                assert current or int(d[7]) == 0, d
                assert int(d[8]) == reuse and int(d[14]) == len(prompt) - reuse, (case, d)
                rows.append(dict(case=case, read=int(d[14]), reused=int(d[8]),
                                 pp_ms=float(d[3]), decode_ms=float(d[4]),
                                 ttft_ms=round(1000 * (stamps[0] - begin), 2),
                                 stream_ms=round(1000 * (stamps[-1] - stamps[0]), 2),
                                 wall_ms=round(1000 * (done - begin), 2),
                                 accepted=int(d[6]), offered=int(d[7]), ids=ids))
                print(name, case, d[6], d[7], d[3], d[4], d[8], ids[:2], flush=True)
            print("QUIT", file=p.stdin, flush=True)
            assert p.wait(timeout=60) == 0
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    return dict(mode=mode, trial=trial, ready_ms=ready, slots=int(info["expert_slots"]),
                workers=int(info["pool_workers"]), rows=rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    model = Path(os.environ["QWEN_GGUF"])
    batch = prompts(model)
    for trial, modes in enumerate([["previous", "current"], ["current", "previous"]], 1):
        for mode in modes:
            path = Path(f"{mode}-{trial}.json")
            if not path.exists() and (len(sys.argv) == 1 or path.stem in sys.argv[1:]):
                path.write_text(json.dumps(run(model, batch, mode, trial)) + "\n")
