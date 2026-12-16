#!/usr/bin/env python3
"""Measure single-client and concurrent Strata performance.

Exercise "parallel", --batch and --batch-mtp from docs/BATCHING.md.
Compare a single request with 2, 3 or 4 simultaneous clients, recording
per-client speed and total throughput. Each request uses a random marker
to avoid prefix reuse. Each level needs two passes. Non-streaming responses
provide engine timings. Streaming responses provide client-side time to
first token and queue delay.

usage: strata-conc-bench.py [--levels 1,2,3,4] [--prompt-tokens 8000] [--max-tokens 256]
                            [--repeats 2] [--json out.json] [--label TEXT]
"""
import argparse
import datetime
import json
import os
import random
import re
import statistics
import string
import subprocess
import sys
import threading
import time
import urllib.request

REPO = os.environ.get("STRATA_REPO", "/home/dgbox/Strata")
CFG = os.environ.get("STRATA_CFG", REPO + "/strata-200k.json")
PORT = int(os.environ.get("STRATA_PORT", "8080"))
BASE = f"http://127.0.0.1:{PORT}"

FILLERS = [
    "The configuration parser reads the sections, checks the required fields and builds "
    "the settings used by the scheduler.",
    "If one section fails, the parser still processes the others and returns a list "
    "of diagnostics alongside the partial settings.",
    "The cache stores sections by key. If the version changes, the parser discards "
    "the cached entry and reads the section again.",
]


def cfg_value(key):
    try:
        with open(CFG, encoding="utf-8") as f:
            c = json.load(f)
    except Exception:
        return None
    return c.get(key)


def api_key():
    return cfg_value("api_key") or ""


def server_cmdline():
    """Record the arguments of the running engine."""
    try:
        out = subprocess.run(["pgrep", "-f", "engine/strata --serve"], capture_output=True, text=True).stdout.split()
        for pid in out[:1]:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode().split("\0")
            return " ".join(x for x in cmd if x)
    except Exception:
        pass
    return ""


def engine_version():
    try:
        req = urllib.request.Request(BASE + "/props", headers={"Authorization": f"Bearer {api_key()}"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.load(r).get("build_info")
    except Exception:
        return None


def batch_slots():
    """Read the actual slot count from concurrency.serving in /v1/status."""
    for path in ("/v1/status", "/metrics"):
        try:
            req = urllib.request.Request(BASE + path, headers={"Authorization": f"Bearer {api_key()}"})
            with urllib.request.urlopen(req, timeout=15) as r:
                d = json.load(r)
        except Exception:
            continue
        for k in ("concurrency", "live"):
            v = d.get(k)
            if isinstance(v, dict):
                for kk in ("serving", "slots", "batch_slots"):
                    if isinstance(v.get(kk), int):
                        return v[kk]
                if isinstance(v.get("slots"), dict):
                    return len(v["slots"])
    return None


def make_prompt(tokens, ratio):
    """Generate an approximate token count with a random marker.

    The ratio estimates tokens per character. Check prompt_n in the response
    for the actual token count.
    """
    marker = "".join(random.choices(string.ascii_uppercase + string.digits, k=10))
    body = []
    n = 0
    while n < tokens / ratio:
        body.append(f"[{marker}-{len(body)}] " + random.choice(FILLERS))
        n += len(body[-1])
    text = "\n".join(body)
    return text, marker


def post(path, payload, stream=False, timeout=900):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {api_key()}"})
    return urllib.request.urlopen(req, timeout=timeout)


def one_request(prompt_tokens, max_tokens, ratio, stream_mode):
    """Return engine timings or client TTFT and wall time for one request."""
    text, marker = make_prompt(prompt_tokens, ratio)
    payload = {"messages": [{"role": "user", "content": text + "\nBriefly summarize this text."}],
               "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none"}
    t0 = time.time()
    ttft = None
    if stream_mode:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
        resp = post("/v1/chat/completions", payload, stream=True)
        gen = 0
        timings = None
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                d = json.loads(body)
            except Exception:
                continue
            if d.get("timings"):
                timings = d["timings"]
            if d.get("usage"):
                gen = d["usage"].get("completion_tokens", gen)
            for ch in d.get("choices", []):
                delta = ch.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece and ttft is None:
                    ttft = time.time() - t0
                gen += len(piece)
        wall = time.time() - t0
        return {"ok": True, "ttft_s": ttft, "wall_s": wall, "gen_n": gen,
                "prompt_s": (timings or {}).get("prompt_per_second"),
                "gen_s": (timings or {}).get("predicted_per_second"),
                "prompt_n": (timings or {}).get("prompt_n")}
    resp = post("/v1/chat/completions", payload)
    d = json.loads(resp.read().decode())
    wall = time.time() - t0
    t = d.get("timings") or {}
    return {"ok": True, "wall_s": wall, "ttft_s": None,
            "gen_n": d.get("usage", {}).get("completion_tokens"),
            "prompt_n": t.get("prompt_n"), "prompt_s": t.get("prompt_per_second"),
            "gen_s": t.get("predicted_per_second"),
            "draft_ok": t.get("draft_n_accepted"), "draft_n": t.get("draft_n")}


def run_level(n, prompt_tokens, max_tokens, ratio, repeats):
    """Repeat one load level with n simultaneous requests."""
    rows = []
    for _ in range(repeats):
        results = [None] * n
        errs = [None] * n

        def worker(i):
            try:
                results[i] = one_request(prompt_tokens, max_tokens, ratio, stream_mode=True)
            except Exception as e:
                errs[i] = f"{type(e).__name__}: {e}"

        ths = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        t0 = time.time()
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        wall_all = time.time() - t0
        rows.append({"n": n, "wall_all_s": wall_all,
                     "clients": [r for r in results if r], "errors": [e for e in errs if e]})
    return rows


def med(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return statistics.median(v) if v else None


def summarize(level_rows):
    out = []
    for row in level_rows:
        cl = row["clients"]
        gen = [c.get("gen_n") or 0 for c in cl]
        ttft = [c.get("ttft_s") for c in cl]
        decode = [(c["gen_n"] / (c["wall_s"] - c["ttft_s"])) for c in cl
                  if c.get("gen_n") and c.get("ttft_s") is not None and c["wall_s"] > c["ttft_s"]]
        out.append({"n": row["n"], "clients_ok": len(cl), "errors": row["errors"],
                    "prompt_n": med([c.get("prompt_n") for c in cl]),
                    "wall_all_s": round(row["wall_all_s"], 2),
                    "gen_per_client": med(gen), "gen_total": sum(gen),
                    "ttft_med_s": round(med(ttft) or 0, 2),
                    "ttft_max_s": round(max([t for t in ttft if t is not None] or [0]), 2),
                    "decode_client_med": round(med(decode) or 0, 1),
                    "throughput_total": round(sum(gen) / row["wall_all_s"], 1) if row["wall_all_s"] else 0})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="1,2,3,4")
    ap.add_argument("--prompt-tokens", type=int, default=8000)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--warm-tokens", type=int, default=2000)
    ap.add_argument("--json", default=None)
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    ratio = float(os.environ.get("STRATA_TOKENS_PER_CHAR", "0.28"))  # original estimate
    ver = engine_version()
    slots = batch_slots()
    print(f"Server {BASE}, engine {ver}, slots (concurrency.serving) {slots}")
    print(f"Engine arguments {server_cmdline()[:400]}")
    print(f"Warming up with {a.warm_tokens} tokens...")
    one_request(a.warm_tokens, 64, ratio, stream_mode=False)

    data = {"label": a.label, "engine": ver, "batch_slots": slots,
            "cmdline": server_cmdline(), "config": CFG,
            "prompt_tokens": a.prompt_tokens, "max_tokens": a.max_tokens,
            "repeats": a.repeats, "levels": [], "ts": datetime.datetime.now().isoformat()}
    for n in [int(x) for x in a.levels.split(",")]:
        print(f"\n=== {n} concurrent requests ({a.repeats} repeats) ===")
        rows = run_level(n, a.prompt_tokens, a.max_tokens, ratio, a.repeats)
        summ = summarize(rows)
        for s in summ:
            print(f"  n={s['n']} ok={s['clients_ok']} wall={s['wall_all_s']}s "
                  f"tokens/client={s['gen_per_client']} total={s['gen_total']} "
                  f"TTFT median={s['ttft_med_s']}s max={s['ttft_max_s']}s "
                  f"decode/client={s['decode_client_med']} tok/s "
                  f"throughput={s['throughput_total']} tok/s")
            if s["errors"]:
                print("   errors", s["errors"])
        data["levels"].append({"n": n, "runs": rows, "summary": summ})
        time.sleep(3)

    out = a.json or f"/home/dgbox/logs/conc-{datetime.date.today()}-{re.sub(r'[^a-z0-9]+', '-', a.label.lower()).strip('-')}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"\nJSON: {out}")


if __name__ == "__main__":
    main()
