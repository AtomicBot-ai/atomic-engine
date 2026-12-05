"""Compare two CUDA workers on the same GGUF and greedy token IDs."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

from qwen4_cuda import response


def measure(a, label, exe, prompt):
    log = a.out / (label + ".log")
    command = [str(exe), "--serve", "--model", str(a.model), "--max-context", str(a.context)]
    rows = []
    with log.open("w") as err, subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True
    ) as worker:
        try:
            response(worker, "READY")
            for i in range(a.repeats + 1):
                fields, ids, _ = response(worker, "DONE", f"GEN {a.tokens} temperature=0 {prompt}")
                if len(ids) != int(fields[1]) or len(ids) < 2 or fields[5] not in ("length", "stop"):
                    raise RuntimeError(fields)
                rows.append(dict(warmup=i == 0, ids=ids, done=fields,
                                 tps=1000 * len(ids) / float(fields[4])))
        finally:
            if worker.poll() is None:
                print("QUIT", file=worker.stdin, flush=True)
    if worker.returncode:
        raise RuntimeError(f"{exe} exited with {worker.returncode}. See {log}")
    median = statistics.median(row["tps"] for row in rows[1:])
    result = dict(command=command, sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                  prompt=prompt, median_tps=median, rows=rows)
    (a.out / (label + ".json")).write_text(json.dumps(result), encoding="utf-8")
    print(label, round(median, 2), [round(row["tps"], 2) for row in rows], flush=True)
    if a.qwen4_iq2:
        flags = "graphs=1 attention=1 pass=1 mix=1 q5_bf16=1 qfuse=1 group=1"
        if flags not in log.read_text(errors="replace") or not all(int(r["done"][7]) for r in rows):
            raise RuntimeError(f"Missing Qwen4 IQ2 CUDA optimizations or MTP. See {log}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("fixture", type=Path, help="space or comma separated prompt token IDs")
    p.add_argument("out", type=Path)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--qwen4-iq2", action="store_true", help="require fast CUDA and MTP in both workers")
    a = p.parse_args()
    ids = a.fixture.read_text(encoding="utf-8-sig").replace(",", " ").split()
    if not ids or a.repeats < 1 or a.tokens < 2 or len(ids) + a.tokens > a.context:
        p.error("need a nonempty prompt, at least one repeat and room for at least two output tokens")
    prompt = ",".join(str(int(x)) for x in ids)
    a.out.mkdir(parents=True)
    ref = measure(a, "reference", a.reference.resolve(), prompt)
    new = measure(a, "candidate", a.candidate.resolve(), prompt)
    print(f"Decode change {100 * (new['median_tps'] / ref['median_tps'] - 1):+.2f}%")
    for i, (r, n) in enumerate(zip(ref["rows"], new["rows"])):
        if r["ids"] != n["ids"]:
            first = next((j for j, pair in enumerate(zip(r["ids"], n["ids"])) if pair[0] != pair[1]),
                         min(len(r["ids"]), len(n["ids"])))
            raise RuntimeError(f"Request {i} differs at output index {first}")
    print("All output IDs matched.")


if __name__ == "__main__":
    main()
