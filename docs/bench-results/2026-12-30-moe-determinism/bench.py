"""Run from a fresh directory with build/strata-poly.exe and QWEN_GGUF."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter as now

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-29-memory-speed"))
from measure import prompts

MODES = {
    "default": [],
    "plain": ["--no-draft", "--window", "1", "--lookup", "0"],
    "deterministic": ["--deterministic"],
}


def run(model, batch, mode, trial):
    name = f"{mode}-{trial}"
    cmd = [os.environ.get("POLY_EXE", "build/strata-poly.exe"), "--serve", "--model", str(model),
           "--max-context", "4096", "--eos-ids", "2147483647", "--no-grammar",
           "--ple-io", "mmap", *MODES[mode]]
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
            assert (info.get("deterministic") == "1") == (mode == "deterministic")
            for i, case in enumerate([0, 1, 2, 3, 3]):
                req = "GEN 64 temperature=0 " + ",".join(map(str, batch[case]))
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
                assert len(ids) == int(d[1]) == 64 and int(d[2]) == 1024 and d[5] == "length", d
                assert mode == "default" or int(d[7]) == 0, d
                if i != 4 or mode == "deterministic":
                    assert int(d[8]) == 0 and int(d[14]) == 1024, d
                rows.append(dict(case=case, repeat=i == 4, read=int(d[14]), reused=int(d[8]),
                                 pp_ms=float(d[3]), decode_ms=float(d[4]),
                                 ttft_ms=round(1000 * (stamps[0] - begin), 2),
                                 stream_ms=round(1000 * (stamps[-1] - stamps[0]), 2),
                                 wall_ms=round(1000 * (done - begin), 2),
                                 accepted=int(d[6]), offered=int(d[7]), ids=ids))
                print(name, i, d[3], d[4], d[8], ids[:2], flush=True)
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
    for trial, modes in enumerate([list(MODES), list(reversed(MODES))], 1):
        for mode in modes:
            path = Path(f"{mode}-{trial}.json")
            if not path.exists():
                path.write_text(json.dumps(run(model, batch, mode, trial)) + "\n")
