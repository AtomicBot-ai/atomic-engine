"""Run on memory.py logs, in the directory containing those logs."""

import csv
from pathlib import Path
import re
import sys


def fields(line):
    return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)(?= |$)", line)}


def summarize(tags):
    MiB = 1 << 20
    rows = []
    selected = []
    for tag in tags:
        records = list(csv.DictReader(open(tag + ".csv", newline="")))
        msgs = Path(tag + ".log").read_text(errors="replace").splitlines()
        echoed = Path(tag + ".out").read_text(errors="replace").splitlines()
        assert records[0]["stage"] == "before" and records[-1]["stage"] == "exit"
        selected.append("[" + tag + "]")
        selected.extend(
            s
            for s in msgs
            if s.startswith(
                (
                    "MEM_TRIM ",
                    "MEM_CHAT ",
                    "strata serve: prompt ",
                    "strata-poly: VRAM ",
                    "strata-poly: loaded in",
                    "strata-poly: the attention caches",
                    "strata-poly: Muse Auto:",
                    "strata-poly: Muse CUDA host FFN",
                    "strata-poly: Muse CPU IQ cache",
                    "strata-poly: auto:",
                    "strata-poly: the expert cache",
                )
            )
            or "experts outside VRAM in" in s
            or "conversations parked in" in s
        )
        selected.extend(
            s
            for s in echoed
            if s.startswith(("INFO ", "CSTAT ", "VRAM ", "DONE ", "READY "))
        )
        selected.append("")
        trims = [fields(s) for s in msgs if s.startswith("MEM_TRIM ")]
        chats = [fields(s) for s in msgs if s.startswith("MEM_CHAT ")]
        stages = [r for r in records if r["stage"] == "ready" or r["n"]]
        assert len(trims) == len(stages) == len(chats) + 1, (
            tag,
            len(trims),
            len(stages),
            len(chats),
        )
        base = records[0]
        for r in records:
            r["gpu_delta"] = round(float(r["gpu_used"]) - float(base["gpu_used"]), 1)
            r["available_drop"] = round(
                float(base["available"]) - float(r["available"]), 1
            )
        for r, t, a in zip(stages, trims, [dict(count=0, bytes=0)] + chats):
            assert t["both"] + t["cold"] <= t["mirror"]
            r.update({k: round(v / MiB, 2) for k, v in t.items()})
            r["parked"] = a["count"]
            r["parked_mib"] = round(a["bytes"] / MiB, 2)
        rows.extend(records)
    with open("results.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f, dict.fromkeys(k for r in rows for k in r), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)
    Path("selected.txt").write_text("\n".join(selected))


if __name__ == "__main__":
    summarize(sys.argv[1:])
