"""Single GPU, one patched engine, profile modes a/t/w or time modes A/T/W.

Usage: python bench.py TAG SLOTS a8 a32
Use 'auto' for automatic placement or pass a fixed number of expert slots.
"""

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

tag, slots, *cases = sys.argv[1:]
if not cases or not all(c[0] in "ATWFatwf" and c[1:] in ("8", "32") for c in cases):
    raise ValueError(cases)
model = Path(os.environ["QWEN4_GGUF"])
env = dict(
    os.environ, STRATA_POLY_PREFILL_PCIE="1", BENCH_PLAN="".join(c[0] for c in cases)
)
for name in ("STRATA_GPU_EXPERTS", "STRATA_POLY_STAGED_TILES", "STRATA_POLY_QSA_UNION"):
    env.pop(name, None)
if slots != "auto":
    env["STRATA_GPU_EXPERTS"] = str(int(slots))
cmd = [
    "build/strata-poly.exe",
    "--serve",
    "--model",
    str(model),
    "--max-context",
    "33792",
    "--prompt-batch",
    "1024",
    "--prompt-cache",
    "0",
    "--conversation-cache-mib",
    "0",
    "--ple-io",
    "mmap",
    "--trace-events",
]


def token_ids():
    # Deterministic synthetic code and event data, greedy vocabulary pieces, no user inputs.
    with model.open("rb") as f:

        def number(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return f.read(number("Q")).decode("utf8", "replace")

        def skip(t):
            if t == 8:
                f.seek(number("Q"), 1)
            elif t == 9:
                k, m = number("I"), number("Q")
                for _ in range(m):
                    skip(k)
            else:
                f.seek([1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][t], 1)

        f.seek(16)
        for _ in range(number("Q")):
            key, t = string(), number("I")
            if key == "tokenizer.ggml.tokens":
                assert t == 9 and number("I") == 8
                vocab = {string(): i for i in range(number("Q"))}
                break
            skip(t)
    ids = []
    for i in range(1200):
        s = (
            f"User: inspect sample_{i}.py and check the returned list.\n"
            f"Assistant: reading file {i}.\nTool result:\n"
            f"def get_active_{i}(records, minimum={i % 37}):\n"
            f"    return [r.name for r in records if r.enabled and r.count >= minimum]\n"
            f"Test case {i}: expected {i % 13} items, observed {i % 17} items.\n"
        )
        s = s.replace(" ", "\u0120").replace("\n", "\u010a")
        while s:
            k = min(16, len(s))
            while k and s[:k] not in vocab:
                k -= 1
            if not k:
                raise ValueError(s[:15])
            ids.append(vocab[s[:k]])
            s = s[k:]
        if len(ids) >= 32768:
            return ids


ids = token_ids()
logits = Path("first.f32")
if logits.exists():
    raise FileExistsError(logits)
warm = list(range(1001, 1257))


def request(p, tokens, amount):
    line = ",".join(map(str, tokens))
    trace = []
    out = []
    start = time.perf_counter()
    print(f"GEN {amount} temperature=0 " + line, file=p.stdin, flush=True)
    for msg in p.stdout:
        if msg.startswith("T "):
            if not out:
                first = time.perf_counter()
            out.append(int(msg.split()[1]))
        elif msg.startswith("TTRACE "):
            trace.append(json.loads(msg[7:]))
        elif msg.startswith(("ERR", "BAD")):
            raise RuntimeError(msg)
        elif msg.startswith("DONE "):
            break
    else:
        raise RuntimeError("engine exited")
    if not out or int(msg.split()[8]) or int(msg.split()[2]) != len(tokens):
        raise RuntimeError(msg)
    return dict(
        input_hash=hashlib.sha256(line.encode()).hexdigest(),
        ttft_s=first - start,
        ids=out,
        done=msg.strip(),
        trace=trace,
    )


with (
    open(tag + ".log", "xb") as err,
    open(tag + ".jsonl", "x") as raw,
    subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=err,
        text=True,
    ) as p,
):
    try:
        for msg in p.stdout:
            if msg.startswith("READY"):
                break
        else:
            raise RuntimeError("see " + tag + ".log")
        request(p, warm, 2)
        last = 0
        for index, case in enumerate(cases, 1):
            n = int(case[1:]) * 1024
            if last == n:
                request(p, warm, 2)
            time.sleep(0.25)
            row = dict(tag=tag, slots=slots, index=index, case=case, n=n)
            row.update(request(p, [n // 1024] + ids[1:n], 8))
            last = n
            blob = logits.read_bytes()
            if len(blob) != 248320 * 4:
                raise RuntimeError("unexpected first logits size")
            logits.rename(f"{tag}-{index}.f32")
            row["logit_sha256"] = hashlib.sha256(blob).hexdigest()
            print(json.dumps(row, separators=(",", ":")), file=raw, flush=True)
            print(
                {k: v for k, v in row.items() if k not in ("trace", "input_hash")},
                flush=True,
            )
    finally:
        if p.poll() is None:
            print("QUIT", file=p.stdin, flush=True)
