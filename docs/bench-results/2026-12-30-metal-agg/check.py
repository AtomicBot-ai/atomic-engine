"""Validate output equivalence and summarize paired Metal worker timings."""
import json
from pathlib import Path
from statistics import median
import sys


def read(root, model, version, mode, trial):
    name = f"{model}-{mode}-{trial}-{version}.json"
    data = json.loads((root / name).read_text())
    assert (model, mode, trial) == (data["model"], data["mode"], data["trial"])
    rows = {r["case"]: r for r in data["rows"]}
    assert len(data["rows"]) == 5 and rows.keys() == {"warm", "fresh", "double", "left", "right"}
    branch = "right" if trial == 1 else "left"
    for key, row in rows.items():
        assert row["reused"] == (2048 if key == branch else 0)
        assert row["reused"] + row["read"] == (3072 if key in ("left", "right") else 2048)
        assert len(row["ids"]) == 64 and len(row["first_sha256"]) == 64
        if mode == "auto":
            assert min(row["halves"]) > 0, (name, key)
        else:
            assert row["halves"] == [0, 0], (name, key)
    return tuple(data[k] for k in ("slots", "experts", "workers", "fnv", "n_vocab")), rows


def medians(rows):
    return [median(f(r) for r in rows) for f in (
        lambda r: 1000*r["read"]/r["pp_ms"], lambda r: r["ttft_ms"],
        lambda r: r["wall_ms"], lambda r: 63000/r["stream_ms"])]


def check(root, model):
    runs = {(v, m, t): read(root, model, v, m, t)
            for v in ("before", "after") for m, t in (("auto", 1), ("auto", 2), ("off", 1))}
    configs = {conf for conf, _ in runs.values()}
    print(model, "slots/experts/workers/FNV/vocab", configs)
    assert len(configs) == 1
    ref = runs["before", "auto", 1][1]
    fields = ("first_sha256", "ids", "accepted", "offered")
    for (version, mode, trial), (_, rows) in runs.items():
        errors = [(case, k) for case, r in rows.items() for k in fields if r[k] != ref[case][k]]
        print(version, mode, trial, "differences", errors)
        if (version, mode) != ("before", "off"):
            assert not errors, errors
        else:
            assert ("double", "first_sha256") in errors, "baseline did not reproduce the discrepancy"
    print("Prefill tok/s, first token ms, 64 tokens ms, generation tok/s")
    for mode in ("auto", "off"):
        for case in ("2048", "3072", "branch"):
            values = []
            for v in ("before", "after"):
                groups = [rs for (version, m, _), (_, rs) in runs.items() if (version, m) == (v, mode)]
                if case == "2048":
                    sample = [g[k] for g in groups for k in ("fresh", "double")]
                else:
                    sample = [g[k] for g in groups for k in ("left", "right")
                              if bool(g[k]["reused"]) == (case == "branch")]
                values.append(medians(sample))
            a, b = values
            print(mode, case, *([round(t, 2) for t in row] for row in values),
                  "change %", [round(100*(y/x-1), 2) for x, y in zip(a, b)])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    for model in sys.argv[2:] or ["q4", "lfm"]:
        check(Path(sys.argv[1]), model)
