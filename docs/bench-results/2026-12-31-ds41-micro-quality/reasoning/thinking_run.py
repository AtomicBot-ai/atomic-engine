"""Paired greedy DS41 reasoning subset. Run in a clean directory with model.json and reason.jsonl."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


spec = json.loads(Path("model.json").read_text())
binary = Path("bin/head/strata-poly").resolve()
head = Path("kit", Path(spec["micro"][0]).name).resolve()
assert digest(head) == spec["micro"][2]
assert not any(k.startswith("STRATA_") for k in os.environ)
assert (
    digest(Path("reason.jsonl"))
    == "e65bf1c2c2aed6c32a4123c91532867dc8651f9eb4805c6ec623d8046de6ab79"
)
weights = Path("weights").resolve()
for name, size, _ in spec["base"] + [spec["draft"]]:
    assert (weights / name).stat().st_size == size
items = [json.loads(line) for line in open("reason.jsonl")]
assert len(items) == len(set((x["id"], x["setting"]) for x in items)) == 200
assert len([x for x in items if x["id"][0] == "m"]) == 200


def digest_tokens(tokens):
    return hashlib.sha256(",".join(map(str, tokens)).encode()).hexdigest()


def read(p):
    line = p.stdout.readline()
    if not line or line.startswith("ERR"):
        raise RuntimeError(line or "engine EOF")
    return line.split()


def run(mode):
    tag = mode + "-reason"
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
    meta = dict(
        command=cmd, binary=digest(binary), start=time.time(), inputs=digest(Path("reason.jsonl"))
    )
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
                reasoning = x["setting"] == "thinking"
                end = tokens.index(128822) if reasoning and 128822 in tokens else None
                if reasoning:
                    final = [] if end is None else tokens[end + 1 :]
                    count = len(tokens) if end is None else end
                else:
                    final = tokens
                    count = 0
                print(
                    json.dumps(
                        dict(
                            id=x["id"],
                            setting=x["setting"],
                            sha=x["sha"],
                            final=final,
                            reasoning_tokens=count,
                            closed=end is not None,
                            output_sha=digest_tokens(tokens),
                            done=row,
                            seconds=time.monotonic() - start,
                        )
                    ),
                    file=out,
                )
                if i % 10 == 9 or i < 4:
                    print(
                        tag,
                        i + 1,
                        x["id"],
                        x["setting"],
                        count,
                        len(final),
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
    with open(tag + ".log") as stream:
        meta["profile"] = [
            line.strip() for line in stream
            if line.startswith(("DS41_AUTO mode=", "DS41_CONTEXT_LOADED", "strata-poly: DS41 Auto mode="))
        ]
    meta["finish"] = time.time()
    Path(tag + ".json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    run("b40")
    run("full")
    print("COMPLETE")
