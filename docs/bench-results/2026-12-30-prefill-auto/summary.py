"""Compare paired workers. Require the deterministic path to match exactly."""
import json
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
for family in ("q4", "q36", "lfm"):
    for trial in ("normal", "fixed"):
        def load(mode, folder=root / "candidate"):
            return json.loads((folder / f"{family}-{mode}-{trial}.json").read_text())
        a, b = load("base"), load("auto")
        if trial == "normal":
            # Only changed branches were rerun. Retain the initial Qwen4
            # single-call records and replace the rechecked cases by name.
            final = load("auto", root)
            if final["slots"] != b["slots"]:
                raise ValueError("slot count changed on recheck")
            revised = {r["case"]: r for r in final["rows"]}
            b["rows"] = [revised.get(r["case"], r) for r in b["rows"]]
        if (a["slots"], a["experts"]) != (b["slots"], b["experts"]):
            raise ValueError(f"placement changed: {family} {trial}")
        print(family, trial, "slots", a["slots"], "/", a["experts"])
        rows = list(zip(a["rows"], b["rows"], strict=True))
        for x, y in rows:
            if x["case"] != y["case"] or x["read"] != y["read"] or x["reused"] or y["reused"]:
                raise ValueError("unpaired input")
            differences = [k for k in ("first_sha256", "ids", "offered", "accepted") if x[k] != y[k]]
            if differences:
                print(" ", x["case"], differences)
                if trial == "fixed":
                    raise ValueError("deterministic output changed")
        for length in (1024, 2048):
            out = []
            for worker in (a, b):
                fresh = [r for r in worker["rows"] if r["read"] == length]
                out.append([median(1000 * length / r["pp_ms"] for r in fresh)] +
                           [median(r[k] for r in fresh) for k in ("ttft_ms", "wall_ms", "expert_h2d")])
            print(" ", length, "tok/s, first ms, total ms, expert bytes",
                  *([round(v) for v in metrics] for metrics in out),
                  f"{100 * (out[1][0] / out[0][0] - 1):+.1f}%")
