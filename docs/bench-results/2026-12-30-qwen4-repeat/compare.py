"""Compare the paired Qwen4 traces and retain evidence at the first difference."""
import csv
import hashlib
import json
from pathlib import Path
import sys


def first(a, b, field):
    assert len(a) == len(b)
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x[field] != y[field]), None)


def summarize(folder, mode):
    a, b = [json.loads((folder / f"{mode}-{i}.json").read_text()) for i in (1, 2)]
    assert a["slots"] == b["slots"] and a["cache_set"] == b["cache_set"]
    assert len(a["requests"]) == len(b["requests"]) == 7
    for i, (x, y) in enumerate(zip(a["requests"], b["requests"])):
        assert x["case"] == y["case"] == i
        for req in (x, y):
            assert len(req["pf"]) == 40
            assert all(row[:3] == [j, 1023, 0] for j, row in enumerate(req["pf"]))
            if mode.startswith("plain-"):
                assert [s[0] for s in req["steps"]] == list(range(1023, 1087))
        t = next((k for k, pair in enumerate(zip(x["tokens"], y["tokens"])) if pair[0] != pair[1]), None)
        # Only compare scores and placement up to and including the first differing pick.
        limit = t + 1 if t is not None else 64
        cpu = first(x["pf"], y["pf"], 6)
        layer = cpu if cpu is not None else 0
        z = dict(mode=mode, case=i, slots=a["slots"], cache_set=a["cache_set"],
                 pf_cache=first(x["pf"], y["pf"], 7), pf_cpu=cpu,
                 pf_route=first(x["pf"], y["pf"], 5),
                 step_cache=first(x["steps"][:limit], y["steps"][:limit], 2)
                 if mode.startswith("plain-") else None,
                 score=first(x["top"][:limit], y["top"][:limit], 4), token=t)
        for suffix, req in (("a", x), ("b", y)):
            def put(key, value):
                z[f"{key}_{suffix}"] = value

            put("reply", hashlib.sha256(str(req["tokens"]).encode()).hexdigest())
            put("accepted", req["accepted"])
            put("offered", req["offered"])
            put("pf_spare", req["pf"][layer][3] if cpu is not None else None)
            put("pf_count", req["pf"][layer][4] if cpu is not None else None)
            put("first_cache", req["steps"][0][2])
            put("first_logits", req["top"][0][4])
            if t is not None and t < len(req["top"]):
                top = req["top"][t]
                for key, val in zip(("leader", "logit", "runner_up", "second_logit"), top[:4]):
                    put(key, val)
            else:
                for key in ("leader", "logit", "runner_up", "second_logit"):
                    put(key, None)
        yield z


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows = [row for path in sorted(folder.glob("*-1.json")) for row in summarize(folder, path.stem[:-2])]
    w = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
