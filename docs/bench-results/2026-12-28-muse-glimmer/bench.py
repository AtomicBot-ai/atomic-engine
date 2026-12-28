"""One warmup and a fixed set of independent Muse coding requests with Auto."""
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

worker, model, *options = sys.argv[1:]
if options not in ([], ["--full-graph"]):
    raise SystemExit("Usage: bench.py WORKER MODEL [--full-graph]")
graph = "--full-graph" in options
mode = "auto"
metal = sys.platform == "darwin"
payload = Path("inputs.json").read_bytes()
contexts = {
    "ec7eded4c880554994a3e74b27ac3eebd78f9fdaad62094b02268bd65c84995c": 4096,
    "277e30d3f0ade4d87dc0241f3752b5122b63f2eb908726846cbbeaf146b16772": 16384,
    "1f8fc09ebe376e1d74b5755e63e261550018109948ddf817a86e8d3e066fde44": 32768,
}
context = contexts[hashlib.sha256(payload).hexdigest()]
cases = json.loads(payload)
cmd = [str(Path(worker).resolve()), "--model", model, "--auto", "--serve",
       "--eos-ids", "200008,200001", "--max-context", str(context), "--lookup", "0",
       "--prompt-cache", "0", "--conversation-cache-mib", "0", "--threads", "12"]
env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
if graph:
    env["STRATA_MUSE_FULL_GRAPH"] = "1"
stream = "".join(f"GEN {n} temperature=0 {','.join(map(str, ids))}\n" for _, ids, n in cases)
with open(mode + ".err", "w") as err, open(mode + ".out", "w") as out:
    subprocess.run(cmd, input=stream + "QUIT\n", text=True, env=env, stdout=out, stderr=err,
                   check=True, timeout=600)
log = Path(mode + ".err").read_text()
if graph:
    reports = re.findall(r"Muse full graph captures=1 replays=(\d+) fallback=(\d+)", log)
    if (len(reports) < 2 or int(reports[-1][0]) <= int(reports[0][0])
            or int(reports[-1][1]) or "paired FFN (4 warps)" not in log):
        raise RuntimeError("Expected paired FFN and full graph replay after warm-up without fallback")
rows = []
ids = []
for line in Path(mode + ".out").read_text().splitlines():
    if line.startswith("T "):
        ids.append(int(line.split()[1]))
    elif line.startswith("DONE "):
        name, prompt, limit = cases[len(rows)]
        _, n, plen, pp, tg, stop, hits, offered, reuse, *_ = line.split()
        assert 1 < len(ids) == int(n) <= limit and int(plen) == len(prompt) and int(reuse) == 0, line
        assert stop in ("length", "stop") and float(pp) > 0 and float(tg) > 0, line
        rows.append(dict(task=name, prompt=int(plen), output=int(n), pp_ms=float(pp),
                         tg_ms=float(tg), stop=stop, hits=int(hits), offered=int(offered),
                         reuse=int(reuse), ids=ids))
        ids = []
    elif line.startswith("ERR"):
        raise RuntimeError(line)
assert len(rows) == len(cases) and not ids
Path(mode + ".json").write_text(json.dumps(rows))
print(mode, "prefill", statistics.median(r["prompt"]*1000/r["pp_ms"] for r in rows[1:]),
      "decode", statistics.median((r["output"]-1)*1000/r["tg_ms"] for r in rows[1:]), flush=True)
if metal or "Muse DFlash2 Q4_0" in log:
    markers = ["Muse neural tree 1634 params, 7 nodes", "Muse DFlash2 Q4_0",
               "Muse indexed draft vocabulary, base 70659" if metal else "52/52 GPU FFN"]
else:
    markers = ["Muse repeat net MUSERP01 enabled", "Muse IQ2 decode enabled",
               "repeat tree, learned selector", "MMQ 1"]
    if "staged IQ2 target" in log:
        markers.extend(["CUDA streaming, window 4", "prompt batch 32"])
        if not any(f"{count}/52 GPU FFN" in log for count in (50, 51)):
            raise RuntimeError("Unexpected number of streamed FFN layers")
    else:
        markers.append("52/52 GPU FFN")
for marker in markers:
    if marker not in log:
        raise RuntimeError("Missing " + marker)
assert sum(r["offered"] for r in rows[1:]) > 0
