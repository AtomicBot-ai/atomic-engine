"""Opt-in Qwen4 Metal prompt staging smoke. Supply a local GGUF and two reserve sizes that give partial caches."""
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path


def check(exe, model, reserve, smaller_cache_reserve, progress=lambda: None):
    args = [str(exe), "--model", str(model), "--serve", "--metal-optimize", "--no-graphs", "--no-draft",
            "--window", "1", "--lookup", "0", "--ple-io", "mmap", "--kv", "fp16", "--kv-whole",
            "--max-context", "2048", "--prompt-batch", "64", "--stage-mib", "16", "--stage-ahead", "64",
            "--cpu-share", "0", "--expert-swaps", "0", "--ram-experts-mib", "-1", "--conversation-cache-mib", "0",
            "--eos-ids", "2147483647", "--vram-reserve-mib", str(reserve)]
    env = dict(os.environ, STRATA_METAL_STAGE_RING="1", STRATA_FREEZE_EXPERTS="1")
    env.pop("STRATA_GPU_EXPERTS", None)  # VRAM cannot resize an explicitly fixed slot count.
    env.pop("STRATA_POLY_STAGE_RING", None)
    lines = queue.Queue()
    trace = []
    end = time.monotonic() + 180
    with subprocess.Popen(args, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as proc:
        def read():
            for line in proc.stdout:
                lines.put(line.rstrip())
            lines.put(None)

        thread = threading.Thread(target=read, daemon=True)
        thread.start()

        def send(command):
            proc.stdin.write(command + "\n")
            proc.stdin.flush()

        def until(prefix):
            tokens = []
            while time.monotonic() < end:
                progress()
                try:
                    line = lines.get(timeout=1)
                except queue.Empty:
                    continue
                if line is None or line.startswith(("ERR", "SERR")):
                    raise RuntimeError((line, trace[-8:]))
                trace.append(line)
                if line.startswith("T "):
                    tokens.append(int(line.split()[1]))
                if line.startswith(prefix):
                    return line, tokens
                if line.startswith("DONE "):
                    raise RuntimeError(("premature completion", prefix, line))
            raise TimeoutError(trace[-8:])

        def generate(seed, count):
            tokens = ",".join(str((seed + 37 * j) % 31000 + 1) for j in range(count))
            send("GEN 8 temperature=0 turn_at=-1 " + tokens)

        try:
            info, _ = until("INFO ")
            slots = int(re.search(r"expert_slots=(\d+)", info)[1])
            until("READY ")
            generate(39, 67)
            first, tokens = until("DONE ")
            assert len(tokens) == 8, first
            generate(71, 1025)
            partial, _ = until("PP ")
            done, total = map(int, partial.split()[1:3])
            assert 0 < done < total, partial
            send("STOP")
            stopped, tokens = until("DONE ")
            assert not tokens and " cancel " in stopped, stopped
            send("VRAM " + str(smaller_cache_reserve))
            resized, _ = until("VRAM ")
            new_slots = int(re.search(r"expert_slots=(\d+)", resized)[1])
            assert 0 < new_slots < slots, (info, resized)
            generate(83, 87)
            recovered, ids = until("DONE ")
            assert len(ids) == 8 and int(recovered.split()[8]) == 0, recovered
            generate(91, 48)
            until("DONE ")
            generate(83, 87)
            replay, again = until("DONE ")
            assert int(replay.split()[8]) == 0 and ids == again, (recovered, replay, ids, again)
            send("QUIT")
            report, _ = until("strata-poly: Metal stage rounds=")
            assert int(re.search(r"half reuses=(\d+)", report)[1]) > 0, report
            assert proc.wait(timeout=10) == 0
            return trace
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            thread.join(timeout=3)


if __name__ == "__main__":
    exe, model, reserve, resized = sys.argv[1:]
    print("\n".join(check(Path(exe), Path(model), int(reserve), int(resized))))
