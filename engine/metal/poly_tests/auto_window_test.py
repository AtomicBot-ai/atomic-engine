"""Check the partial-cache window choice and greedy output on a recurrent MoE."""
import os
import subprocess
import sys

exe, model = sys.argv[1:]


def generate(choice, *args, automatic=False):
    env = dict(os.environ, STRATA_GPU_EXPERTS="5", STRATA_AUTO_WINDOW=choice)
    run = subprocess.run([exe, "--model", model, "--tokens", "1,2,3,4,5", "--max-new", "16",
                          "--max-context", "128", "--prompt-batch", "32", "--threads", "2",
                          "--kv", "q8_0", *args], env=env, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    assert ("partial-cache Metal unified memory: auto --window 2" in run.stderr) == automatic, run.stderr
    ids = list(map(int, run.stdout.strip().split(",")))
    assert len(ids) == 16, run.stderr
    return ids


control = generate("0")
assert generate("1", automatic=True) == control
assert generate("1", "--window", "4") == control
print("Metal partial cache and explicit window: 16 greedy tokens match")
