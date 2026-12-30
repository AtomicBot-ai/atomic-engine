"""Summarize bench.py measurements. Run in the directory containing the logs."""

from collections import Counter, defaultdict
import array
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path


def fields(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


def write_csv(name, rows):
    with open(name, "w", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def floats(blob):
    a = array.array("f", blob)
    if sys.byteorder == "big":
        a.byteswap()
    return a


def probability(values):
    top = max(values)
    weights = [math.exp(x - top) for x in values]
    z = sum(weights)
    return [x / z for x in weights]


results = []
events = []
logs = []
times = defaultdict(list)
refs = {}
for tag in sys.argv[1:]:
    rows = [json.loads(line) for line in Path(tag + ".jsonl").read_text().splitlines()]
    keys = (
        "LAYER_",
        "GR_CHECK ",
        "PREFILL_PCIE ",
        "strata-poly: cache set ",
        "strata-poly: loaded in ",
        "strata serve: prompt ",
    )
    lines = [
        line
        for line in Path(tag + ".log").read_text(errors="replace").splitlines()
        if line.startswith(keys)
    ]
    logs.extend(["[" + tag + "]", *lines, ""])
    blocks = ("\n".join(lines)).split("LAYER_CASE ")[1:]
    if len(rows) != len(blocks):
        raise ValueError(f"{tag}: missing requests")
    for d, block in zip(rows, blocks):
        lines = block.splitlines()
        case = d["case"]
        n = d["n"]
        info = fields(lines[0])
        assert (
            int(info["index"]) == d["index"]
            and info["mode"] == case[0]
            and int(info["tokens"]) == n - 1
        )
        (pc,) = [fields(line) for line in lines if line.startswith("PREFILL_PCIE ")]
        assert int(pc["tokens"]) == n - 1 and int(d["done"].split()[8]) == 0
        (check,) = [fields(line) for line in lines if line.startswith("GR_CHECK ")]
        assert int(check["calls"]) == 80 * (n // 1024) and check["mode"] == case[0]
        assert all(
            int(check[key]) == 0
            for key in ["r", "packed", "lo", "inject", "gate", "mixed", "q8"]
        )
        total = Counter()
        parts = Counter()
        span = None
        for line in lines:
            if line.startswith("LAYER_SPAN "):
                span = float(fields(line)["ms"])
            elif line.startswith("LAYER_TIME "):
                v = fields(line)
                stage = v["stage"]
                ms = float(v["ms"])
                total[stage.split("_")[0]] += ms
                parts[stage] += ms
                events.append(dict(tag=tag, case=case, index=d["index"], **v))
        if case[0].islower():
            assert span and abs(sum(total.values()) - span) < 0.2
            print(
                tag,
                case,
                "span",
                round(span, 1),
                {k: round(v / span * 100, 2) for k, v in total.items()},
            )
            print(" ".join(f"{k}={v:.1f}" for k, v in parts.most_common()))
        else:
            assert span is None
            if case[0] not in "UV":
                times[(tag, case)].append(d["ttft_s"])
        blob = Path(f"{tag}-{d['index']}.f32").read_bytes()
        assert hashlib.sha256(blob).hexdigest() == d["logit_sha256"]
        logits = floats(blob)
        assert len(logits) == 248320 and logits.index(max(logits)) == d["ids"][0]
        if (tag, n) not in refs:
            assert case[0].lower() == "a"
            refs[tag, n] = (d, logits)
        ref, original = refs[tag, n]
        assert ref["input_hash"] == d["input_hash"]
        delta = max(abs(x - y) for x, y in zip(logits, original))
        tv = (
            0.5
            * sum(
                abs(x - y) for x, y in zip(probability(logits), probability(original))
            )
            if blob != original.tobytes()
            else 0
        )
        results.append(
            dict(
                tag=tag,
                index=d["index"],
                case=case,
                n=n,
                slots=d["slots"],
                ttft_s=round(d["ttft_s"], 6),
                read_ms=pc["dur_ms"],
                expert_h2d_bytes=pc["expert_h2d_bytes"],
                events_ms=span,
                **{
                    k + "_ms": round(total[k], 4) if span else None
                    for k in ("moe", "gdn", "attn", "other", "draft")
                },
                equal_ids=d["ids"] == ref["ids"],
                equal_logits=d["logit_sha256"] == ref["logit_sha256"],
                max_abs_logit_delta=delta,
                total_variation=tv,
                logit_sha256=d["logit_sha256"],
                ids=" ".join(map(str, d["ids"])),
                input_hash=d["input_hash"],
            )
        )
        print(
            case,
            "TTFT",
            round(d["ttft_s"], 4),
            "same ids",
            results[-1]["equal_ids"],
            "max delta",
            delta,
        )
for key, t in times.items():
    print(key, "median", round(statistics.median(t), 5), "range", min(t), max(t))
write_csv("results.csv", results)
if events:
    write_csv("events.csv", events)
Path("stderr.txt").write_text("\n".join(logs))
