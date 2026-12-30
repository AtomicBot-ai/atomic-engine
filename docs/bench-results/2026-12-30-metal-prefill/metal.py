"""Paired Metal staging runs. Run from a fresh directory with build/strata-poly."""
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
from time import perf_counter as clock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-30-prefill-vast"))
from bench import cases, prompts


def run(model, cap, batch, mode, trial, probe=False, *, binary="build/strata-poly", inputs=None):
    name = f"{model}-{mode}-{trial}" + ("-noagg" if probe else "")
    if binary != "build/strata-poly":
        name += "-" + Path(binary).name
    path = Path(name + ".json")
    if path.exists():
        return
    args = [binary, "--model", model + ".gguf", "--serve", "--deterministic",
            "--no-grammar", "--eos-ids", "2147483647", "--max-context", "4096",
            "--prompt-batch", "1024", "--ram-experts-mib", "-1"]
    if model == "q4":
        args += ["--ple-io", "mmap"]
    if mode == "off":
        args += ["--stage-ring", "0"]
    if mode == "early":
        args += ["--stage-ahead", "1023"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env["STRATA_GPU_EXPERTS"] = str(cap)
    if probe:
        env["STRATA_METAL_MOE_AGG"] = "0"
    scores = Path("first.f32")
    assert not scores.exists()
    rows = []
    log = Path(name + ".log")
    print(name)
    with log.open("xb") as stderr:
        start = clock()
        p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=stderr, text=True, env=env)
        try:
            info = {}
            for line in p.stdout:
                if line.startswith("INFO "):
                    info.update(x.split("=", 1) for x in line.split() if "=" in x)
                if line.startswith("READY "):
                    break
            else:
                raise RuntimeError(log.read_text()[-1400:])
            ready = round(1000 * (clock() - start), 2)
            assert info["deterministic"] == "1" and int(info["expert_slots"]) == cap, info
            requests = list(cases(batch, trial)) if inputs is None else inputs
            for case, ids, reuse in requests:
                if probe and case != "double":
                    continue
                req = "GEN 64 temperature=0 " + ",".join(map(str, ids))
                stamps, tokens = [], []
                t = clock()
                print(req, file=p.stdin, flush=True)
                for line in p.stdout:
                    if line.startswith("T "):
                        stamps.append(clock())
                        tokens.append(int(line.split()[1]))
                    elif line.startswith("DONE "):
                        end = clock()
                        d = line.split()
                        break
                    elif line.startswith(("BAD", "ERR")):
                        raise RuntimeError(line)
                else:
                    raise RuntimeError(log.read_text()[-1300:])
                print(name, case, d[3:9])
                assert int(d[1]) == len(tokens) == 64 and d[5] == "length", d
                assert int(d[2]) == len(ids) and int(d[8]) == reuse and int(d[14]) == len(ids)-reuse, d
                rows.append(dict(case=case, read=int(d[14]), reused=reuse, pp_ms=float(d[3]),
                                 decode_ms=float(d[4]), ttft_ms=round(1000*(stamps[0]-t), 2),
                                 stream_ms=round(1000*(stamps[-1]-stamps[0]), 2),
                                 wall_ms=round(1000*(end-t), 2), ids=tokens,
                                 accepted=int(d[6]), offered=int(d[7])))
            print("QUIT", file=p.stdin, flush=True)
            assert p.wait(timeout=90) == 0
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    raw = log.read_text()
    events = [s.split() for s in raw.splitlines() if s.startswith("METAL_AB ")]
    fnv = re.search(r"cache set \d+ experts fnv (\w+)", raw)
    buf = scores.read_bytes()
    size = len(buf) // len(rows)
    assert len(events) == len(rows) == (1 if probe else len(requests)) and fnv
    assert size and size % 4 == 0 and len(buf) == size*len(rows)
    for i, (row, (_, a, b, wait, route)) in enumerate(zip(rows, events)):
        row.update(first_sha256=hashlib.sha256(buf[i*size:(i+1)*size]).hexdigest(),
                   halves=[int(a), int(b)], ring_wait_ms=float(wait), route_wait_ms=float(route))
    scores.rename(name + ".f32")
    path.write_text(json.dumps(dict(model=model, mode=mode, trial=trial, ready_ms=ready,
                                    n_vocab=size//4, workers=int(info["pool_workers"]),
                                    experts=int(info["experts"]), slots=cap, fnv=fnv[1], rows=rows))+"\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    model, cap = sys.argv[1:3]
    batch = prompts(Path(model + ".gguf"))
    if sys.argv[3:] == ["--probe"]:
        for mode in ("auto", "off"):
            run(model, int(cap), batch, mode, 1, probe=True)
        sys.exit(0)
    for trial, modes in [(1, ["auto", "off", "early"]), (2, ["early", "off", "auto"])]:
        for mode in modes:
            run(model, int(cap), batch, mode, trial)
