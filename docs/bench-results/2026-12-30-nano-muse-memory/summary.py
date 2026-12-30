"""Compare stored CUDA runs. No model or GPU needed."""
import json
from pathlib import Path
from statistics import median
from measure import events

root = Path(__file__).parent / "runs"


def read(tag):
    return [json.loads(line) for line in (root / (tag+".jsonl")).read_text().splitlines()]


def report(group, final):
    before = read(group+"-before")
    after = read(group+"-"+final)
    assert len(before) == 4 and len(after) == (4 if group == "muse" else 6)
    assert [r["seed"] for r in before] == [0, 1, 2, 3]
    assert [r["seed"] for r in after] == [0, 1, 2, 3] + ([] if group == "muse" else [2, 2])
    for r in after:
        assert r["read"] == 512 and r["end"] == "length"
        assert len(r["ids"]) == 32 and r["ids"] == before[r["seed"]]["ids"]
    print(group, len(after), "matches")
    for sample in (before, after):
        fresh = [r for r in sample if r["case"] == "fresh"]
        assert len(fresh) == 3
        print("pp, gen, first, total", [round(median(f(r) for r in fresh), 2) for f in (
            lambda r: 512000/r["pp_ms"], lambda r: 31000/r["stream_ms"],
            lambda r: r["ttft_ms"], lambda r: r["total_ms"])])
    trace = events(root / f"{group}-{final}.stderr")
    assert len([e for e in trace if e["phase"] == "done"]) == len(after)
    changes = [e for e in trace if "operation" in e]
    expected = {"nano": ["advise_nano_pages", "reduce_nano_cache", "recover_nano_cache"],
                "muse-hybrid": ["advise_muse_pages", "reduce_muse_tiles", "recover_muse_tiles"],
                "muse": []}[group]
    assert len(changes) == 2 * len(expected)
    if not changes:
        return
    field = "gpu_stage" if group == "nano" else "cpu_tiles"
    for i, op in enumerate(expected):
        a, b = changes[2*i:2*i+2]
        assert a["phase"] == "balance_before" and b["phase"] == "balance_after"
        assert a["operation"] == b["operation"] == op
        for key in ("gpu_experts", "gpu_kv", "host_ffn"):
            assert a.get(key) == b.get(key)
        assert a[field] == b[field] if i == 0 else (a[field] > b[field] if i == 1 else a[field] < b[field])
        print(op, "MiB delta", {k: round((b[k]-a[k])/2**20, 2) for k in ("process_rss", "gpu_free", field)})
    assert changes[-1][field] == changes[0][field]
    done = [e[field] for e in trace if e["phase"] == "done"]
    assert done[-2] == changes[3][field] and done[-1] == changes[5][field]
    print("seed 2 total ms normal / trimmed / restored", [r["total_ms"] for r in after if r["seed"] == 2])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    report("nano", "final")
    report("muse", "after")
    report("muse-hybrid", "after")
