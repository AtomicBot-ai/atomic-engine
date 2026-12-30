"""Report only the runs collected after compilation. Keep the first series separate."""
import json
from pathlib import Path
import re
from statistics import median
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "runs"
ref = {}
for name in ("baseC", "packedC", "offC"):
    measured = []
    log = (root / (name+".stderr")).read_text()
    splits = re.findall(r"Nano split: cpu=(\d+) cached=(\d+)", log)
    rows = list(map(json.loads, (root / (name+".jsonl")).read_text().splitlines()))
    assert len(splits) == len(rows) == 4
    for i, (r, (cpu, hits)) in enumerate(zip(rows, splits)):
        assert r["seed"] == i and r["read"] == 256 and not r["reused"]
        assert len(r["ids"]) == 24 and ref.setdefault(i, r["ids"]) == r["ids"]
        if i:
            measured.append((256000/r["pp_ms"], 23000/r["tg_ms"], r["ttft_ms"],
                             r["wall_ms"], int(cpu), int(hits)))
    print(name, re.search(r"batch=\d+", log)[0], re.search(r"\d+ slots", log)[0])
    print("pp, tg, first ms, done ms, CPU, hits",
          *(round(median(col), 2) for col in zip(*measured)))

probe = {r["case"]: r for r in map(json.loads, (root/"nano-pressure.jsonl").read_text().splitlines())}
assert probe["cancel"]["end"] == "cancel"
assert all(probe[k]["ids"] == ref[1] for k in ("fresh", "trimmed", "recovered"))
for line in (root/"nano-pressure.stderr").read_text().splitlines():
    if line.startswith("POLY_MEMORY "):
        s = json.loads(line[12:])
        if s["phase"] in ("ready", "balance_after"):
            print(s.get("operation", "ready"), "MiB", {k:s[k]/2**20 for k in
                  ("gpu_free", "gpu_stage", "gpu_experts", "gpu_kv")})
