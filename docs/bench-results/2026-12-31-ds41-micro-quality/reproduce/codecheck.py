"""One disposable, offline Linux container per HumanEval completion. No host eval."""

import concurrent.futures
import json
import re
import secrets
import subprocess
import sys
from pathlib import Path

from prepare import human, sha, tokenizer

IMAGE = "python@sha256:c5ba3deef00c7758561a0f03c26f44f10589263d40e732b8748e0d1f38f6dd89"
HARNESS = r"""
import sys, json, os, random, signal
x=json.load(sys.stdin)
end=os._exit
signal.alarm(7)
with open(os.devnull,'w') as f:
    os.dup2(f.fileno(),1)
    os.dup2(f.fileno(),2)
try:
    checks={'__name__':'reference'}
    exec(compile(x['prompt'],'prompt','exec'), checks)
    exec(compile(x['test'],'tests','exec'), checks)
except BaseException:
    end(91)
try:
    sub={'__name__':'submission'}
    exec(compile(x['code'],'submission','exec'),sub)
    name=x['entry_point']
    if not callable(sub.get(name)): end(43)
    checks[name]=sub[name]
    random.seed(1214)
    checks['check'](sub[name])
except SyntaxError: end(42)
except AssertionError: end(44)
except BaseException: end(45)
end(41)
"""


def sandbox(payload):
    name = "microeval-" + secrets.token_hex(10)
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--network=none",
        "--cpus=1",
        "--memory=256m",
        "--memory-swap=256m",
        "--pids-limit=16",
        "--read-only",
        "--security-opt=no-new-privileges",
        "--cap-drop=ALL",
        "--user=65534:65534",
        "--ulimit",
        "cpu=3:4",
        "--ulimit",
        "nofile=64:64",
        "--log-driver=none",
        "-i",
        IMAGE,
        "python",
        "-I",
        "-S",
        "-B",
        "-c",
        HARNESS,
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=json.dumps(payload).encode(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=20)
        raise RuntimeError("container infrastructure timeout")
    rc = proc.returncode
    if rc in (91, 125, 126, 127) or rc < 0:
        raise RuntimeError((rc, proc.stderr[:300]))
    return {
        41: "pass",
        42: "syntax",
        43: "missing_function",
        44: "assertion",
        45: "exception",
        137: "resource_limit",
        142: "timeout",
        152: "cpu_limit",
    }.get(rc, "abnormal_exit")


def clean(text):
    text = text.strip("\r\n")
    match = re.fullmatch(r"\s*```(?:python3?|py)?[ \t]*\r?\n(.*?)\r?\n```\s*", text, re.I | re.S)
    return match[1] if match else text


def lines(path):
    return [json.loads(s) for s in open(path)]


def decode(tok, item):
    ids = item["tokens"]
    return tok.decode(ids[:-1] if ids[-1:] == [1] else ids, skip_special_tokens=False)


def process(mode):
    tasks = human()
    tok = tokenizer()
    raw = lines("b40-h.jsonl" if mode == "b40" else "full-hm.jsonl")[:164]
    inputs = lines("inputs.jsonl")[:164]
    assert len(raw) == len(inputs) == 164
    dest = Path(mode + "-checks.jsonl")
    done = {x["id"]: x for x in lines(dest)} if dest.exists() else {}

    def check(i):
        item = raw[i]
        assert item["id"] == inputs[i]["id"] == "h" + str(i)
        assert item["sha"] == inputs[i]["sha"]
        text = decode(tok, item)
        digest = sha(text.encode())
        if item["id"] in done:
            assert done[item["id"]]["output_sha"] == digest
            return
        x = tasks[i]
        payload = {k: x[k] for k in ("prompt", "entry_point", "test")}
        payload["code"] = clean(text)
        if item["done"][5] == "length":
            status = "cutoff"
        else:
            status = sandbox(payload)
        return dict(
            id=item["id"],
            mode=mode,
            output_sha=digest,
            status=status,
            stripped_fence=payload["code"] != text.strip("\r\n"),
        )

    with open(dest, "a", buffering=1) as out, concurrent.futures.ThreadPoolExecutor(4) as pool:
        for record in pool.map(check, range(164)):
            if record:
                print(json.dumps(record), file=out)
    rows = lines(dest)
    assert len(rows) == len(set(r["id"] for r in rows)) == 164
    print(mode, sum(r["status"] == "pass" for r in rows), "of 164", flush=True)


if __name__ == "__main__":
    for mode in sys.argv[1:] or ["b40", "full"]:
        assert mode in ("full", "b40")
        process(mode)
