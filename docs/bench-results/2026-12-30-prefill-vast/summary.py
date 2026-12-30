"""Compare first logits, full responses and rates for the paired Vast trials."""
import json
from pathlib import Path
from statistics import median
import sys


def read(folder, model, mode, trial):
    data = json.loads((folder / f"{model}-{mode}-{trial}.json").read_text())
    rows = {r["case"]: r for r in data["rows"]}
    assert data["trial"] == trial and data["mode"] == mode and data["model"] == model
    expected_lengths = dict(warmup=256, p1=1024, p2=1024, p3=1024, repeat=1024,
                            edge=1025, double=2048, left=3072, right=3072)
    assert len(data["rows"]) == 9 and rows.keys() == expected_lengths.keys()
    for name, row in rows.items():
        assert len(row["ids"]) == 64 and len(row["first_sha256"]) == 64
        expected = 0
        if name == "repeat":
            expected = 1023
        elif name == ("right" if trial == 1 else "left"):
            expected = 2048
        assert row["reused"] == expected
        assert row["read"] == expected_lengths[name] - expected
    return data, rows


def metrics(rows):
    return [median(f(r) for r in rows) for f in (
        lambda r: 1000*r["read"]/r["pp_ms"], lambda r: r["ttft_ms"],
        lambda r: r["wall_ms"], lambda r: 63000/r["stream_ms"],
        lambda r: r["expert_h2d"]/(1 << 30))]


def sample(runs, mode, case):
    result = []
    for trial in (1, 2):
        rows = runs[mode, trial][1]
        if case == "1024":
            result += [rows[name] for name in ("p1", "p2", "p3")]
        elif case in ("cold", "branch"):
            result += [rows[k] for k in ("left", "right")
                       if bool(rows[k]["reused"]) == (case == "branch")]
        else:
            result.append(rows[case])
    return result


def compare(folder, model):
    runs = {(m, t): read(folder, model, m, t) for m in ("base", "fast") for t in (1, 2)}
    configs = {(d["slots"], d["experts"], d["workers"], d["n_vocab"]) for d, _ in runs.values()}
    print(folder.name, model, "slots/experts/workers/vocab", sorted(configs))
    reference = runs["base", 1][1]
    mismatches = []
    for (mode, trial), (_, rows) in runs.items():
        for case, row in rows.items():
            ref = reference["p3" if case == "repeat" else case]
            for key in ("first_sha256", "ids", "accepted", "offered"):
                if ref[key] != row[key]:
                    mismatches.append((mode, trial, case, key))
    print("differences vs first base", mismatches)
    print("case: pp/s, first ms, wall ms, stream/s, GiB [base -> fast], changes %, layer packs")
    for case in ("1024", "edge", "double", "cold", "branch", "repeat"):
        a, b = [sample(runs, m, case) for m in ("base", "fast")]
        ma, mb = metrics(a), metrics(b)
        packs = [sorted({r["layer_packs"] for r in group}) for group in (a, b)]
        print(case, *([round(v, 2) for v in x] for x in (ma, mb)),
              [round(100*(y/x-1), 1) if x else None for x, y in zip(ma, mb)], packs)
    return not mismatches and len(configs) == 1


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    root = Path(sys.argv[1])
    folders = sorted(root.glob("*/hardware.txt")) if not (root/"hardware.txt").exists() else [root/"hardware.txt"]
    if not folders:
        raise ValueError("No hardware records")
    ok = True
    for f in folders:
        models = ["q4"] if f.parent.name.endswith("-capped") else ["q4", "q36"]
        if f.parent.name == "rtx3070" or (f.parent/"lfm-base-1.json").exists():
            models.append("lfm")
        for model in models:
            ok &= compare(f.parent, model)
    sys.exit(0 if ok else 1)
