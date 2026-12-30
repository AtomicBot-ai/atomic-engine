"""Summarize bench.py outputs for one model and machine."""
import json
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
results = {}
for mode in ("default", "plain", "deterministic"):
    pair = [json.loads((root / f"{mode}-{i}.json").read_text()) for i in (1, 2)]
    a, b = (run["rows"] for run in pair)
    assert all([r["case"] for r in run] == [0, 1, 2, 3, 3] for run in (a, b))
    matches = [x["ids"] == y["ids"] for x, y in zip(a, b)]
    repeats = [run[3]["ids"] == run[4]["ids"] for run in (a, b)]
    print(mode, "slots", [run["slots"] for run in pair],
          "same across starts", matches, "immediate repeats", repeats,
          "reused", [run[4]["reused"] for run in (a, b)])
    rows = a[1:4] + b[1:4]
    results[mode] = [
        median(1000 * r["read"] / r["pp_ms"] for r in rows),
        median(1000 * (len(r["ids"])-1) / r["stream_ms"] for r in rows),
        median(r["ttft_ms"] for r in rows),
        median(r["wall_ms"] for r in rows),
        median(run[4]["ttft_ms"] for run in (a, b)),
    ]
    print("pp/s, stream/s, first ms, total ms, repeated first ms",
          [round(v, 2) for v in results[mode]])
    if mode == "deterministic" and not (all(matches) and all(repeats)):
        raise SystemExit("Deterministic outputs diverged")
for mode in ("default", "plain"):
    print("deterministic vs", mode, [round(100 * (y/x-1), 1)
                                    for x, y in zip(results[mode], results["deterministic"])])
