"""Compare Metal staging modes using saved requests, including cache hits."""
import json
from pathlib import Path
from statistics import median
import sys

MODES = ("off", "auto", "early")
FRESH = ("p1", "p2", "p3")


def load(root, model, mode, trial):
    obj = json.loads((root/f"{model}-{mode}-{trial}.json").read_text())
    assert (obj["model"], obj["mode"], obj["trial"]) == (model, mode, trial)
    rows = {row["case"]: row for row in obj["rows"]}
    lengths = dict(warmup=256, p1=1024, p2=1024, p3=1024, repeat=1024, edge=1025,
                   double=2048, left=3072, right=3072)
    assert rows.keys() == lengths.keys() and len(obj["rows"]) == len(lengths)
    branch = "right" if trial == 1 else "left"
    for key, r in rows.items():
        expected = 2048 if key == branch else 1023 if key == "repeat" else 0
        assert r["reused"] == expected and r["read"] == lengths[key]-expected
        assert len(r["ids"]) == 64 and len(r["first_sha256"]) == 64
        if mode == "off":
            assert r["halves"] == [0, 0]
        elif key in FRESH:
            assert min(r["halves"]) > 0
    conf = tuple(obj[k] for k in ("slots", "experts", "workers", "fnv", "n_vocab"))
    return conf, rows


def metrics(group):
    return [round(median(fn(r) for r in group), 2) for fn in (
        lambda r: 1000*r["read"]/r["pp_ms"], lambda r: r["ttft_ms"], lambda r: r["wall_ms"],
        lambda r: 63000/r["stream_ms"], lambda r: r["ring_wait_ms"], lambda r: r["route_wait_ms"],
        lambda r: sum(r["halves"]))]


def compare(root, model):
    runs = {(m, t): load(root, model, m, t) for m in MODES for t in (1, 2)}
    configs = {v[0] for v in runs.values()}
    print(model, "slots/experts/workers/fnv/vocabulary", configs)
    assert len(configs) == 1
    ref = runs["auto", 1][1]
    diffs, repeats = [], []
    for (mode, trial), (_, rows) in runs.items():
        for case, r in rows.items():
            base = ref["p3" if case == "repeat" else case]
            fields = ("first_sha256", "ids", "accepted", "offered")
            keys = [key for key in fields if r[key] != base[key]]
            if keys:
                diffs.append((mode, trial, case, keys))
                if "ids" in keys:
                    first = next(i for i, (a, b) in enumerate(zip(r["ids"], base["ids"]), 1) if a != b)
                    print(mode, trial, case, "first different token", first)
            same = runs[mode, 1][1]["p3" if case == "repeat" else case]
            if any(r[key] != same[key] for key in fields):
                repeats.append((mode, trial, case))
    print("Differences within mode", repeats)
    print("Differences from first auto", diffs)
    if (root/f"{model}-auto-1-noagg.json").exists():
        probes = {}
        for mode in ("auto", "off"):
            test = json.loads((root/f"{model}-{mode}-1-noagg.json").read_text())
            assert test["fnv"] == runs[mode, 1][0][3]
            row, = test["rows"]
            assert row["case"] == "double" and row["reused"] == 0
            assert test["slots"] == runs[mode, 1][0][0] and len(row["ids"]) == 64
            assert bool(min(row["halves"])) == (mode == "auto")
            probes[mode] = [row[k] for k in fields]
            print(mode, "without aggregation matches", [m for m in MODES
                if all(row[k] == runs[m, 1][1]["double"][k] for k in fields)])
        print("Equal without aggregation", probes["off"] == probes["auto"])
    print("Prefill tok/s, TTFT ms, total ms, generation tok/s, ring wait ms, router wait ms, buffer fills")
    for mode in MODES:
        samples = [runs[mode, n][1] for n in (1, 2)]
        for case in ("1024", "pass1", "pass2", "later", "edge", "double", "cold", "branch", "repeat"):
            if case in ("1024", "pass1", "pass2"):
                chosen = samples if case == "1024" else [samples[int(case[-1])-1]]
                group = [s[k] for s in chosen for k in FRESH]
            elif case == "later":
                group = [s[k] for s in samples for k in FRESH[1:]]
            elif case in ("cold", "branch"):
                group = [s[k] for s in samples for k in ("left", "right")
                         if bool(s[k]["reused"]) == (case == "branch")]
            else:
                group = [s[case] for s in samples]
            print(mode, case, *metrics(group))
    return not repeats and not diffs


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    ok = [compare(Path(sys.argv[1]), m) for m in (sys.argv[2:] or ["q4", "lfm"])]
    sys.exit(0 if all(ok) else 1)
