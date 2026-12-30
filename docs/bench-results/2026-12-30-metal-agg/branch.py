"""Follow up the slow Qwen4 branch using alternating 3072-token inputs."""
import json
from pathlib import Path
import sys
from compare import cases, prompts, run
from check import medians


def test(root):
    reference = json.loads((root / "q4-auto-1-before.json").read_text())
    ref = {r["case"]: r for r in reference["rows"]}
    for binary in ("before", "final"):
        obj = json.loads((root / f"q4-auto-3-{binary}.json").read_text())
        for k in ("fnv", "slots", "experts", "workers", "n_vocab"):
            assert obj[k] == reference[k]
        assert len(obj["rows"]) == 9
        for i, row in enumerate(obj["rows"]):
            key = ("left", "right")[i % 2]
            assert row["case"] == key and row["reused"] == (2048 if i else 0)
            assert row["read"] + row["reused"] == 3072
            for k in ("first_sha256", "ids", "accepted", "offered"):
                assert row[k] == ref[key][k], (binary, i, key, k)
        group = obj["rows"][1:]
        print(binary, "prefill, first ms, total ms, decode", [round(v, 2) for v in medians(group)])
        print(binary, "stream ms", [r["stream_ms"] for r in group])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    if len(sys.argv) == 1:
        batch = prompts(Path("q4.gguf"))
        branches = list(cases(batch, 1))[-2:]
        follow = [(key, ids, 2048) for key, ids, _ in branches]
        inputs = [branches[0]] + list(reversed(follow))*4
        for binary in ("final", "before"):
            run("q4", 768, batch, "auto", 3, binary="build/" + binary, inputs=inputs)
    test(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("."))
