#!/usr/bin/env python3
"""Exercise #1012 against a live server by stopping the engine during prefill.

Before v0.1.40.1, a request waiting for the engine to restart could hang
or fail in list.remove(x). An interrupted prefill could take ~300 s to fail.
The request should now resume on the new engine or immediately return HTTP 503
so the client can retry. Time the response after stopping the engine N seconds
into the request. The server restarts the engine automatically.

usage: probe_restart_waiters.py [--kill-after 15] [--out results_restart.json]
"""
import json
import pathlib
import subprocess
import threading
import time
import urllib.error
import urllib.request

REPO = "/home/dgbox/Strata"
CFG = REPO + "/strata-200k.json"
BASE = "http://127.0.0.1:8080"
cfg = json.load(open(CFG, encoding="utf-8"))
KEY, MODEL = cfg["api_key"], cfg.get("model_name", "strata")

FILLER = ("The configuration parser reads the sections, checks the required fields and builds "
          "the settings for the scheduler. If one section fails, the parser collects diagnostics "
          "and continues processing the remaining sections. ")


def big_prompt(tokens: int) -> str:
    # Approximate length using the original 0.28 tokens per character.
    return (FILLER * (int(tokens / 0.28 / len(FILLER)) + 1))[:int(tokens / 0.28)]


def send(rec, label, tokens):
    payload = json.dumps({"model": MODEL, "messages": [{"role": "user",
                        "content": big_prompt(tokens) + "\n\nReply with one word."}],
                        "max_tokens": 32, "stream": True, "reasoning_effort": "none"}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=payload,
                                headers={"Content-Type": "application/json",
                                         "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    out = {"label": label, "prompt_tokens_asked": tokens, "started_at": round(t0, 3),
           "first_delta_s": None, "end_s": None, "http_status": None, "outcome": None,
           "deltas": 0}
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            out["http_status"] = r.status
            for line in r:
                s = line.decode(errors="replace").strip()
                if not s.startswith("data:"):
                    continue
                data = s[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                for ch in obj.get("choices", []):
                    if (ch.get("delta") or {}).get("content"):
                        out["deltas"] += 1
                        if out["first_delta_s"] is None:
                            out["first_delta_s"] = round(time.time() - t0, 2)
        out["outcome"] = "done"
    except urllib.error.HTTPError as e:
        out["outcome"] = f"HTTPError {e.code}"
        out["http_status"] = e.code
        try:
            out["error_body"] = e.read().decode()[:300]
        except Exception:  # noqa: BLE001
            pass
    except Exception as e:  # noqa: BLE001
        out["outcome"] = repr(e)[:200]
    out["end_s"] = round(time.time() - t0, 2)
    print(f"[{label}] status={out['http_status']} outcome={out['outcome']} "
          f"first_delta={out['first_delta_s']} end={out['end_s']} deltas={out['deltas']}")
    rec.append(out)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--kill-after", type=float, default=15.0)
    ap.add_argument("--out", default=str(pathlib.Path(__file__).parent / "results_restart.json"))
    a = ap.parse_args()

    before = subprocess.run(["pgrep", "-f", REPO + "/engine/strata"], capture_output=True, text=True).stdout.split()
    recs = []
    threads = [threading.Thread(target=send, args=(recs, f"waiter-{i}", 60000)) for i in range(1, 4)]
    for t in threads:
        t.start()
    time.sleep(a.kill_after)
    killed = subprocess.run(["pkill", "-f", REPO + "/engine/strata"], capture_output=True, text=True)
    kill_at = round(time.time(), 3)
    print(f"Stopped engine after {a.kill_after} s, pkill rc={killed.returncode} (previous PID {before})")
    for t in threads:
        t.join(timeout=420)

    health = None
    for _ in range(80):
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + "/health"), timeout=5) as r:
                h = json.loads(r.read().decode())
            if h.get("loaded"):
                health = {"recovered_after_kill_s": round(time.time() - kill_at, 1), "health": h}
                break
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)

    out = {"kill_after_s": a.kill_after, "engine_pids_before": before, "killed_at": kill_at,
           "requests": recs, "server_recovered": health,
           "log_tail": subprocess.run(["bash", "-c",
                                      f"tail -n 200 {REPO}/strata-200k.log | grep -iE 'engine|restart|503|died|wait' | tail -15"],
                                     capture_output=True, text=True).stdout}
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wrote", a.out)


if __name__ == "__main__":
    main()
