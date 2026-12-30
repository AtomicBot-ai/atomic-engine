"""Compare stock deterministic prefill with the staging options on one GPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter as now

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-29-memory-speed"))
from measure import prompts

def cases(batch, trial):
    yield "warmup", batch[0][:256], 0
    for i in range(1, 4):
        yield f"p{i}", batch[i], 0
    yield "repeat", batch[3], 1023
    # 1024 rows in the first call, then a separate token.
    yield "edge", batch[4] + [batch[0][0]], 0
    yield "double", batch[5] + batch[2], 0
    # Full 2048-token call followed by 1023 and one final token.
    prefix = batch[6] + batch[3] + batch[0][:80]
    branches = [("left", prefix + batch[1][80:]), ("right", prefix + batch[2][80:])]
    if trial == 2:
        branches.reverse()
    for i, (case, ids) in enumerate(branches):
        yield case, ids, i * 2048


def run(family, model, batch, mode, trial, *, deterministic=True, args=(), requests=cases, length=64):
    name = f"{family}-{mode}-{trial}"
    cmd = ["build/strata-poly", "--serve", "--model", str(model), "--max-context", "4096",
           "--eos-ids", "2147483647", "--no-grammar", *args]
    if deterministic:
        cmd.append("--deterministic")
    if mode == "base":
        cmd += ["--stage-ring", "0"]  # pin the historical control on newer builds
    if family == "q4":
        cmd += ["--ple-io", "mmap"]
    if mode == "fast":
        cmd += ["--stage-ring", "1", "--stage-next", "1", "--stage-ahead", "1023",
                "--stage-read-mib", "256"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    if os.getenv("EXPERT_CAP"):
        env["STRATA_GPU_EXPERTS"] = os.environ["EXPERT_CAP"]
    log = Path(name + ".log")
    scores = Path("first.f32")
    if scores.exists():
        raise FileExistsError(scores)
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
            assert (info.get("deterministic") == "1") == deterministic
            for case, prompt, reuse in requests(batch, trial):
                req = f"GEN {length} temperature=0 " + ",".join(map(str, prompt))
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
                assert len(ids) == int(d[1]) == length and int(d[2]) == len(prompt) and d[5] == "length", d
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
    records = [line.split() for line in log.read_text(errors="replace").splitlines()
               if line.startswith("AB ")]
    data = scores.read_bytes()
    row_bytes = len(data) // len(rows)
    assert row_bytes > 0 and row_bytes % 4 == 0
    assert len(data) == len(rows) * row_bytes and len(records) == len(rows)
    for i, (row, (_, checkpoint, h2d, packs)) in enumerate(zip(rows, records)):
        part = data[i*row_bytes:(i+1)*row_bytes]
        row.update(checkpoint_ms=float(checkpoint), expert_h2d=int(h2d), layer_packs=int(packs),
                   first_sha256=hashlib.sha256(part).hexdigest())
    scores.rename(name + ".f32")
    return dict(model=family, n_vocab=row_bytes // 4, mode=mode, trial=trial, experts=int(info["experts"]),
                cap=env.get("STRATA_GPU_EXPERTS"), ready_ms=ready, slots=int(info["expert_slots"]),
                workers=int(info["pool_workers"]), rows=rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    family = sys.argv[1]
    model = Path({"lfm": "lfm.gguf", "q36": "q36.gguf", "q4": "Qwen4-35B-A3B-AD-IQ2_XS-PLE-00001-of-00002.gguf"}[family])
    batch = prompts(model)
    for mode, trial in [("base", 1), ("fast", 1), ("fast", 2), ("base", 2)]:
        path = Path(f"{family}-{mode}-{trial}.json")
        if not path.exists():
            result = run(family, model, batch, mode, trial)
            path.write_text(json.dumps(result) + "\n")
            print("complete", path, result["slots"], result["n_vocab"], flush=True)
