"""Print paired native-worker timings. With no arguments read the archived runs."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys


def metrics(r):
    return {
        "prefill_tps": 1000 * r["read"] / r["pp_ms"],
        "decode_tps": 1000 * r["produced"] / r["decode_ms"],
        "stream_tps": 1000 * (r["produced"] - 1) / r["stream_ms"],
        "ttft_ms": r["ttft_ms"],
        "wall_ms": r["wall_ms"],
    }


def summarize(runs):
    pairs = defaultdict(dict)
    for run in runs:
        assert len(run["requests"]) == (7 if run["tag"].startswith("qwen") else 4)
        print(run["tag"], "ready", run["ready_ms"], "ms", "slots", run["slots"],
              "free", run["start_free_mib"], "held", run["held_free_mib"], "temp", run["temp_c"])
        for event in run["events"]:
            if "operation" in event:
                print(" ", event["phase"], event["operation"],
                      "RSS", round(event["process_rss"] / 2**20, 1),
                      "arena", event["gpu_arena"] // 2**20, "MiB")
        for r in run["requests"]:
            if r["stage"] == "warmup":
                continue
            assert r["read"] == 1024 and r["produced"] == 64 and r["reused"] == 0
            key = r["model"], r["stage"], r["pair"], r["case"]
            assert r["mode"] not in pairs[key]
            pairs[key][r["mode"]] = r

    groups = defaultdict(list)
    repeat = defaultdict(dict)
    for key, pair in sorted(pairs.items()):
        a, b = pair["off"], pair["auto"]
        for mode, r in pair.items():
            repeat[key[:2], mode, key[2]][key[3]] = r["output"]
        groups[key[:2]].append((metrics(a), metrics(b)))
    for group, rows in groups.items():
        print(*group, len(rows), "pairs. Medians off, auto, percent change of medians, paired change, paired range")
        same = sum(pair["off"]["output"] == pair["auto"]["output"]
                   for k, pair in pairs.items() if k[:2] == group)
        print("  Identical outputs between modes:", same)
        for mode in ("off", "auto"):
            a, b = (repeat[group, mode, i] for i in (1, 2))
            common = a.keys() & b.keys()
            print("  Repeat matches", mode, sum(a[i] == b[i] for i in common), "of", len(common))
        for metric in rows[0][0]:
            old = median(a[metric] for a, _ in rows)
            new = median(b[metric] for _, b in rows)
            changes = [100 * (b[metric] / a[metric] - 1) for a, b in rows]
            print(f"{metric:12} {old:8.2f} {new:8.2f} {100*(new/old-1):+6.2f}%"
                  f" {median(changes):+6.2f}% [{min(changes):+.2f}, {max(changes):+.2f}]")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        summarize([json.loads(Path(arg).read_text()) for arg in sys.argv[1:]])
    else:
        summarize([json.loads(line) for line in Path(__file__).with_name("runs.jsonl").read_text().splitlines()])
