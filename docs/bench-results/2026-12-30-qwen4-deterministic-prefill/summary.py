"""Report prefill and compare all first logits, token IDs and MTP counts."""
import json
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
runs = {}
for path in sorted(root.glob("*.json")):
    run = json.loads(path.read_text())
    mode = run["mode"]
    runs.setdefault(mode, []).append(run)


def fresh(mode):
    return [r for run in runs[mode] for r in run["rows"] if r["case"] in ("p1", "p2", "p3")]


def metrics(rows):
    return [median(f(r) for r in rows) for f in (
        lambda r: r["pp_ms"], lambda r: 1024000/r["pp_ms"],
        lambda r: r["ttft_ms"], lambda r: 63000/r["stream_ms"], lambda r: r["wall_ms"],
        lambda r: r["expert_h2d"]/(1 << 30), lambda r: r["checkpoint_ms"])]


def compare(a, b, label):
    for key in ("first_sha256", "ids", "accepted", "offered"):
        if a[key] != b[key]:
            raise ValueError(f"{label} {a['case']} differs in {key}")


order = ["plain", "capped", "mtp", "base", "ring", "fast"]
print("mode slots prefill_ms pp/s TTFT_ms generation/s wall_ms expert_GiB save_ms")
for mode in order:
    group = runs[mode]
    if len(group) != (2 if mode in ("base", "fast") else 1):
        raise ValueError(mode)
    if mode != "plain" and any(run["slots"] != 3846 for run in group):
        raise ValueError(f"{mode} unexpected slot count")
    rows = fresh(mode)
    print(mode, group[0]["slots"], *[round(x, 3) for x in metrics(rows)])
    if any(r["layer_packs"] != int(mode == "fast") for r in rows):
        raise ValueError(f"{mode} unexpected number of layer-major packs")

ref = {r["case"]: r for r in runs["base"][0]["rows"]}
for mode in ("base", "fast", "ring", "mtp"):
    for run in runs[mode]:
        for r in run["rows"]:
            key = {"repeat": "p3", "gap": "p1"}.get(r["case"], r["case"])
            compare(ref[key], r, f"{mode}-{run['trial']}")
    print(mode, "matched", sum(len(run["rows"]) for run in runs[mode]), "requests")
for mode in ("base", "fast"):
    for key in ("repeat", "full", "branch"):
        rows = [r for run in runs[mode] for r in run["rows"] if r["case"] == key]
        print(mode, key, [(r["reused"], r["ttft_ms"]) for r in rows])
a = metrics(fresh("base"))
b = metrics(fresh("fast"))
print("fast vs base (%)", [round(100*(y/x - 1), 2) if x else None for x, y in zip(a, b)])
