"""Paired greedy DS41 pilot. Run in a clean directory with model.json and inputs.jsonl."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


if not __debug__:
    raise SystemExit("Run without -O")
phase = sys.argv[1]
assert phase in ("pilot", "extension")
spec = json.loads(Path("model.json").read_text())
binary = Path("bin/head/strata-poly").resolve()
head = Path("kit", Path(spec["micro"][0]).name).resolve()
assert digest(head) == spec["micro"][2]
assert not any(k.startswith("STRATA_") for k in os.environ)
path = Path(phase) / "inputs.jsonl"
assert (
    digest(path)
    == {
        "pilot": "7a69df7f0f3e73ff78ed0c95b98c04416c029d30e34eae2c78c4be104c3c4273",
        "extension": "b4fb8c6f8689ecb1ff25fd3be645d6849e03f073f144f9fb123d1bcb542a63f2",
    }[phase]
)
weights = Path("weights").resolve()
for name, size, _ in spec["base"] + [spec["draft"]]:
    assert (weights / name).stat().st_size == size
items = [json.loads(line) for line in open(path)]
assert len(items) == len(set(x["id"] for x in items)) == (884 if phase == "extension" else 380)
assert len([x for x in items if x["id"][0] == "m"]) == (720 if phase == "extension" else 280)


def read(p):
    line = p.stdout.readline()
    if not line or line.startswith("ERR"):
        raise RuntimeError(line or "engine EOF")
    return line.split()


def run(mode, part):
    tag = phase + "/" + mode + "-" + part
    cmd = [
        str(binary),
        "--model",
        str(weights / spec["base"][0][0]),
        "--max-context",
        "8192",
        "--serve",
        "--auto",
        "--ds41-draft",
        str(weights / spec["draft"][0]),
        "--expert-threads",
        "16",
        "--ds41-mode",
        mode,
        "--ds41-no-dynamic-cache",
    ]
    if mode == "b40":
        cmd += ["--ds41-micro", str(head)]
    meta = dict(command=cmd, binary=digest(binary), start=time.time(), inputs=digest(path))
    with open(tag + ".jsonl", "x", buffering=1) as out, open(tag + ".log", "x") as log:
        Path(tag + ".json").write_text(json.dumps(meta, indent=2))
        p = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True
        )
        try:
            while True:
                row = read(p)
                if row[:1] == ["READY"]:
                    assert row[1] == "8192"
                    break
            print(tag, "ready", round(time.time() - meta["start"], 2), flush=True)
            for i, x in enumerate(items):
                if x["id"][0] not in part:
                    continue
                csv = ",".join(map(str, x["ids"]))
                assert hashlib.sha256(csv.encode()).hexdigest() == x["sha"]
                start = time.monotonic()
                p.stdin.write(f"GEN {x['cap']} temperature=0 seed=1 {csv}\n")
                p.stdin.flush()
                tokens = []
                while True:
                    row = read(p)
                    if row[:1] == ["T"]:
                        assert len(row) == 2 and 0 <= int(row[1]) < 129280
                        tokens.append(int(row[1]))
                    elif row[:1] == ["DONE"]:
                        break
                assert int(row[1]) == len(tokens) <= x["cap"] and int(row[2]) == len(x["ids"]), row
                assert row[5] in ["stop", "length"] and int(row[8]) == 0, row
                print(
                    json.dumps(
                        dict(
                            id=x["id"],
                            sha=x["sha"],
                            tokens=tokens,
                            done=row,
                            seconds=time.monotonic() - start,
                        )
                    ),
                    file=out,
                )
                if i % 10 == 9 or i in [0, len(items) - 1]:
                    print(
                        tag,
                        i + 1,
                        x["id"],
                        len(tokens),
                        row[5],
                        round(time.time() - meta["start"], 2),
                        flush=True,
                    )
            p.stdin.write("QUIT\n")
            p.stdin.flush()
            p.stdin.close()
            p.stdout.read()
            assert p.wait(timeout=90) == 0
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=30)
    meta["finish"] = time.time()
    Path(tag + ".json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    if phase == "pilot":
        run("b40", "m")
        run("full", "mg")
        run("b40", "g")
    else:
        run("b40", "h")
        run("full", "hm")
        run("b40", "m")
    print("COMPLETE")
