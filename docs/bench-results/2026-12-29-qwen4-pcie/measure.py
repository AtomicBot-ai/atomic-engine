"""Windows single-GPU Qwen4 prefill. NVML counts are device wide, per direction, modulo 2**32."""

import hashlib, json, os, struct, subprocess, sys, threading, time
from pathlib import Path
from pci import count

model = Path(os.environ["QWEN4_GGUF"])
tag = sys.argv[1]
env = dict(os.environ, STRATA_POLY_PREFILL_PCIE="1")
if tag.startswith(("host", "vram")):
    env["STRATA_GPU_EXPERTS"] = sys.argv[2]
if tag.startswith("vram"):
    env["PCIE_BENCH_VRAM"] = "1"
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


def snapshot():
    v = count()
    if any(x[0] or x[1] != 1 for x in v):
        raise RuntimeError(v)
    return (time.perf_counter(), v[0][3], v[1][3])


def run(p, n):
    line = ",".join(map(str, [n // 1024] + ids[1:n]))
    samples = []
    stop = threading.Event()
    errors = []

    def sample():
        try:
            while not stop.wait(0.015):
                samples.append(snapshot())
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=sample)
    first = None
    traces = []
    out = []
    samples.append(snapshot())
    thread.start()
    start = time.perf_counter()
    try:
        print("GEN 8 temperature=0 " + line, file=p.stdin, flush=True)
        for msg in p.stdout:
            if msg.startswith("T "):
                if not out:
                    first = time.perf_counter()
                    stop.set()
                    thread.join()
                    samples.append(snapshot())
                out.append(int(msg.split()[1]))
            if msg.startswith("TTRACE "):
                traces.append(json.loads(msg[7:]))
            if msg.startswith(("ERR", "BAD")):
                raise RuntimeError(msg)
            if msg.startswith("DONE "):
                break
        else:
            raise RuntimeError("worker exited")
    finally:
        stop.set()
        thread.join()
    if not first or int(msg.split()[8]):
        raise RuntimeError(msg)
    if errors:
        raise errors[0]
    deltas = [
        (b[0] - a[0], (b[1] - a[1]) % 2**32, (b[2] - a[2]) % 2**32)
        for a, b in zip(samples, samples[1:])
    ]
    result = dict(
        tag=tag,
        n=n,
        cmd=cmd,
        slots=env.get("STRATA_GPU_EXPERTS"),
        input_hash=hashlib.sha256(line.encode()).hexdigest(),
        ttft_s=first - start,
        rx_bytes=sum(v[1] for v in deltas),
        tx_bytes=sum(v[2] for v in deltas),
        max_gap_s=max(v[0] for v in deltas),
        samples=len(samples),
        ids=out,
        done=msg.strip(),
        trace=traces,
    )
    Path(f"{tag}-{n}.json").write_text(
        json.dumps(dict(**result, nvml=samples), indent=2)
    )
    print({k: v for k, v in result.items() if k not in ("cmd", "trace")}, flush=True)


with (
    open(tag + ".log", "xb") as err,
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
            raise RuntimeError("no READY, see " + tag + ".log")
        print(
            "GEN 2 temperature=0 " + ",".join(map(str, range(1001, 1257))),
            file=p.stdin,
            flush=True,
        )
        for msg in p.stdout:
            if msg.startswith("DONE "):
                break
            if msg.startswith(("ERR", "BAD")):
                raise RuntimeError(msg)
        for n in map(int, sys.argv[3:]):
            time.sleep(0.25)
            run(p, n)
    finally:
        if p.poll() is None:
            print("QUIT", file=p.stdin, flush=True)
