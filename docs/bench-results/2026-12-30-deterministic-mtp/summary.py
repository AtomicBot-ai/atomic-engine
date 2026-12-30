"""Summarize paired launches and verify the first differing token if any."""
import json
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])


def check(a, b):
    if a["ids"] != b["ids"]:
        pos = next(i for i, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y)
        raise ValueError(f"{a['case']} and {b['case']} differ at output index {pos}")
    for key in ("accepted", "offered"):
        if a[key] != b[key]:
            raise ValueError(f"{a['case']} and {b['case']} differ in {key}")


def stats(rows):
    return [median(1000 * r["read"] / r["pp_ms"] for r in rows),
            median(63000 / r["stream_ms"] for r in rows),
            median(r["ttft_ms"] for r in rows),
            median(r["wall_ms"] for r in rows)]


def report(mode):
    runs = [json.loads((root / f"{mode}-{i}.json").read_text()) for i in (1, 2)]
    if runs[0]["slots"] != runs[1]["slots"]:
        raise ValueError("different initial placement sizes")
    a, b = [{r["case"]: r for r in run["rows"]} for run in runs]
    names = ["p0", "p1", "p2", "p3", "repeat"]
    if mode == "current":
        names += ["last", "full", "branch"]
        for key, reuse in (("last", 1023), ("full", 2048), ("branch", 2048)):
            assert sorted([a[key]["reused"], b[key]["reused"]]) == [0, reuse]
        check(a["p1"], b["gap"])
    for r in a, b:
        check(r["p3"], r["repeat"])
    for k in names:
        check(a[k], b[k])
    fresh = [r[k] for r in (a, b) for k in names[1:4]]
    offered = sum(r["offered"] for r in fresh)
    assert (offered > 0) == (mode == "current")
    print(mode, runs[0]["slots"], "slots,", len(names), "matched pairs,",
          sum(r["accepted"] for r in fresh), "accepted of", offered)
    repeated = [r["repeat"] for r in (a, b)]
    result = stats(fresh) + [median(r[k] for r in repeated) for k in ("ttft_ms", "wall_ms")]
    print("pp/s, stream/s, first ms, total ms, repeat first ms, repeat total ms")
    print([round(x, 2) for x in result])
    if mode == "current":
        for name in ("last", "full", "branch"):
            print(name, [(r[name]["reused"], r[name]["ttft_ms"]) for r in (a, b)])
    return result


old = report("previous")
new = report("current")
print("change (%)", [round(100 * (b/a - 1), 1) for a, b in zip(old, new)])
