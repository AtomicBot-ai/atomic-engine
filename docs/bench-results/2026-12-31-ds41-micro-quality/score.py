"""Recompute paired results offline. Never execute submitted code."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np


def metrics(rows):
    strata = defaultdict(list)
    for r in rows:
        strata[r["category"]].append(r["b40_ok"] - r["full_ok"])
    n = len(rows)
    wins = sum(r["change"] == "gain" for r in rows)
    losses = sum(r["change"] == "loss" for r in rows)
    d = wins + losses
    p = min(1.0, 2 * sum(math.comb(d, j) for j in range(min(wins, losses) + 1)) / (2**d))
    rng = np.random.default_rng(1214)
    boot = np.zeros(20000)
    for group in strata.values():
        boot += rng.choice(group, size=(len(boot), len(group))).sum(axis=1)
    ci = np.percentile(100 * boot / n, [2.5, 97.5]).tolist() if boot.std() else None
    stats = dict(
        n=n,
        losses=losses,
        gains=wins,
        delta_pp=100 * (wins - losses) / n,
        paired_bootstrap_95_pp=ci,
        mcnemar_exact_two_sided=p,
        both_correct=sum(r["full_ok"] and r["b40_ok"] for r in rows),
    )
    for mode in ["full", "b40"]:
        stats[mode] = dict(
            correct=sum(r[mode + "_ok"] for r in rows),
            accuracy=100 * sum(r[mode + "_ok"] for r in rows) / n,
            truncated=sum(r[mode + "_finish"] == "length" for r in rows),
            unparsed_stops=sum(
                r[mode + "_finish"] == "stop" and r[mode + "_pred"] is None for r in rows
            ),
            generated=sum(r[mode + "_n"] for r in rows),
        )
    return stats


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_runs(root):
    runs = json.loads((root / "runs.json").read_text())
    assert len({meta["binary"] for meta in runs.values()}) == 1
    outputs = {}
    for tag, meta in runs.items():
        phase, name = tag.split("/")
        mode = name.split("-")[0]
        cmd = meta["command"]
        assert cmd[cmd.index("--ds41-mode") + 1] == mode
        assert "--ds41-no-dynamic-cache" in cmd
        assert (
            cmd[cmd.index("--max-context") + 1] == "8192"
            and cmd[cmd.index("--expert-threads") + 1] == "16"
        )
        assert f"DS41_AUTO mode={mode} verify_swap=0" in meta["profile"]
        assert "DS41_CONTEXT_LOADED actual=8192" in meta["profile"]
        assert meta["finish"] > meta["start"]
        assert (
            meta["inputs"]
            == {
                "pilot": "7a69df7f0f3e73ff78ed0c95b98c04416c029d30e34eae2c78c4be104c3c4273",
                "extension": "b4fb8c6f8689ecb1ff25fd3be645d6849e03f073f144f9fb123d1bcb542a63f2",
            }[phase]
        )
        for x in records(root / (tag + ".jsonl")):
            key = (mode, x["id"])
            assert key not in outputs
            done = x["done"]
            assert done[5] in ("stop", "length") and int(done[8]) == 0
            assert len(x["tokens"]) == int(done[1]) <= {"m": 8, "h": 1024, "g": 384}[x["id"][0]]
            outputs[key] = x
    return outputs


def predict(key, text):
    if key["letters"]:
        match = re.fullmatch(r"\s*([" + key["letters"] + r"])\s*", text)
        return match[1] if match else None
    match = re.search(
        r"(?:^|\n)[ \t]*####[ \t]*([+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?)\s*$", text
    )
    return str(Decimal(match[1].replace(",", ""))) if match else None


def paired(root):
    tasks = records(root / "tasks.jsonl")
    outputs = read_runs(root)
    texts = records(root / "responses.jsonl")
    responses = {(x["mode"], x["id"]): x["text"] for x in texts}
    assert len(tasks) == len({t["sha"] for t in tasks}) == len({t["id"] for t in tasks}) == 1264
    assert len(outputs) == len(texts) == len(responses) == 2 * len(tasks)
    rows = [{k: v for k, v in x.items() if k != "letters"} for x in tasks]
    for mode in ("full", "b40"):
        checks = records(root / "extension" / (mode + "-checks.jsonl"))
        imports = records(root / "extension" / (mode + "-imports.jsonl"))
        results = {x["id"]: x for x in checks}
        corrected = {x["id"]: x for x in imports}
        assert len(checks) == len(results) == 164 and len(corrected) == len(imports)
        assert corrected.keys() <= results.keys()
        for key, row in zip(tasks, rows):
            uid = key["id"]
            run = outputs[mode, uid]
            assert run["sha"] == key["sha"]
            text = responses[mode, uid]
            finish = run["done"][5]
            if uid.startswith("h"):
                check = results[uid]
                assert (
                    check["mode"] == mode
                    and check["output_sha"] == hashlib.sha256(text.encode()).hexdigest()
                )
                pred = check["status"]
                assert (finish == "length") == (pred == "cutoff")
                ok = pred == "pass"
                if uid in corrected:
                    assert pred == "exception" and corrected[uid]["mode"] == mode
                row[mode + "_with_imports"] = corrected.get(uid, check)["status"]
            else:
                pred = predict(key, text)
                ok = (
                    finish == "stop"
                    and pred is not None
                    and (
                        pred == key["answer"]
                        if key["letters"]
                        else Decimal(pred) == Decimal(key["answer"])
                    )
                )
            row.update(
                {
                    mode + "_pred": pred,
                    mode + "_ok": int(ok),
                    mode + "_finish": finish,
                    mode + "_n": int(run["done"][1]),
                }
            )
    for r in rows:
        r["change"] = {1: "gain", -1: "loss", 0: "unchanged correctness"}[
            r["b40_ok"] - r["full_ok"]
        ]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path(__file__).parent / "raw")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = paired(args.raw)
    mm, code, gsm = ([x for x in rows if x["id"].startswith(prefix)] for prefix in "mhg")
    assert (len(mm), len(code), len(gsm)) == (1000, 164, 100)
    diag = [dict(x) for x in code]
    for x in diag:
        for mode in ["full", "b40"]:
            x[mode + "_ok"] = int(x[mode + "_with_imports"] == "pass")
        x["change"] = {1: "gain", -1: "loss", 0: "unchanged correctness"}[
            x["b40_ok"] - x["full_ok"]
        ]
    groups = {
        "MMLU-Pro": mm,
        "HumanEval": code,
        "GSM8K": gsm,
        "HumanEval with imports": diag,
        "MMLU-Pro pilot": mm[:280],
        "MMLU-Pro extension": mm[280:],
        "MMLU-Pro both stopped": [r for r in mm if r["full_finish"] == r["b40_finish"] == "stop"],
    }
    stats = {name: metrics(group) for name, group in groups.items()}
    for name, s in stats.items():
        print(
            f"{name:25} Full {s['full']['correct']}/{s['n']}  B40 {s['b40']['correct']}/{s['n']}  {s['delta_pp']:+.2f} pp  losses {s['losses']} gains {s['gains']}"
        )
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        with (args.out / "paired.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[*rows[0], "full_with_imports", "b40_with_imports"],
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        (args.out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to retain validation")
    main()
