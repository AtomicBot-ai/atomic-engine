"""Measure one Metal Qwen4 KV format, including MTP acceptance and time to first token."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from qwen4_metal import Tokenizer, cases, native


def prompts(tok):
    for ids, _ in cases(tok):
        if len(ids) in (2048, 8192):
            yield ids

    def encode(text):
        return tok.encode(text, parse_special=True)

    start = encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n")
    end = encode("\n\nWrite a detailed 1000 word analysis of these database notes and propose a recovery design."
                 "<|im_end|>\n<|im_start|>assistant\n<think></think>")
    notes = encode("".join(f"Page {i} has sorted keys, a parent pointer and a checksum. "
                           f"Transaction {i+1} splits the page before committing its new root.\n" for i in range(1600)))
    ids = start + notes[:32768 - len(start) - len(end)] + end
    assert len(ids) == 32768
    yield ids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exe")
    ap.add_argument("model", type=Path)
    ap.add_argument("tokenizer")
    ap.add_argument("kv", choices=["fp16", "q8_0"])
    ap.add_argument("--sizes", type=int, nargs="+", choices=[2048, 8192, 32768], default=[2048, 8192, 32768])
    a = ap.parse_args()
    tok = Tokenizer.from_dir(a.tokenizer)
    env = dict(os.environ, STRATA_POLY_QWEN4_METAL_PIECES="1", STRATA_POLY_QWEN4_SPIN="1")
    for key in ("STRATA_FREEZE_EXPERTS", "STRATA_GPU_EXPERTS"):
        env.pop(key, None)
    args = [a.exe, "--serve", "--model", str(a.model), "--kv", a.kv, "--max-context", "33792",
            "--prompt-batch", "64", "--conversation-cache-mib", "0", "--lookup", "0", "--ple-io", "mmap",
            "--qwen4-mtp", "--window", "2"]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as p:
        try:
            if not any(line.startswith("READY ") for line in p.stdout):
                raise RuntimeError("engine did not start")
            native(p, next(cases(tok))[0], 32)
            for ids in prompts(tok):
                if len(ids) not in a.sizes:
                    continue
                native(p, [42, 43], 4)
                start = time.monotonic()
                ts, tokens, pp, accepted, offered, reused, total, finish, n = native(p, ids, 256, require_gpu=True)
                if reused or not offered or n < 2 or finish == "nonfinite":
                    raise RuntimeError((reused, offered, n, finish))
                print(json.dumps(dict(model=a.model.name, kv=a.kv, prompt=len(ids), generated=n, finish=finish,
                                      input_sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                                      prefill=len(ids)*1000/pp, ttft=ts[0]-start, decode=(n-1)/(ts[-1]-ts[0]),
                                      accepted=accepted, offered=offered, seconds=total, tokens=tokens)), flush=True)
        finally:
            if p.poll() is None:
                print("QUIT", file=p.stdin, flush=True)


if __name__ == "__main__":
    main()
