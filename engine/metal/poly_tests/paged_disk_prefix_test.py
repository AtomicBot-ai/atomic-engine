"""One paged Metal worker at a time, using a synthetic Qwen3.5 MoE GGUF."""
from pathlib import Path
import subprocess
import sys
import tempfile


def gen(ids, at=260):
    return f"GEN 12 temperature=0 prefix_at={at} " + ",".join(map(str, ids)) + "\n"


def run(root, requests, batch=False):
    args = [sys.argv[1], "--model", sys.argv[2], "--serve", "--kv", "fp16", "--no-draft", "--no-graphs",
            "--max-context", "1024", "--prompt-batch", "32", "--threads", "2", "--conversation-cache-mib", "0",
            "--basinkv-index", "quest", "--basinkv-resident", "256", "--basinkv-kv-quant", "int8",
            "--basinkv-paged", "--basinkv-hot-quant", "q8_0", "--eos-ids", "2147483647",
            "--shared-prefix-mib", "32", "--shared-prefix-dir", str(root)]
    if batch:
        args += ["--batch", "2"]
    result = subprocess.run(args, text=True, capture_output=True, timeout=45, input=requests + "QUIT\n")
    log = result.stderr
    if batch:
        assert result.returncode == 2 and "cannot replace a pool shared by --batch" in log, log
        return
    assert result.returncode == 0 and "shared_prefix_persist=1" in result.stdout, (log, result.stdout)
    restored, answers = [], []
    for line in result.stdout.splitlines():
        if line.startswith("RESUME "):
            restored.append(int(line.split()[1]))
            answers.append([])
        elif line.startswith("T "):
            answers[-1].append(int(line.split()[1]))
    assert len(answers) == requests.count("GEN ") and all(len(a) == 12 for a in answers), (result.stdout, log)
    print(restored, answers, [line for line in log.splitlines() if "prefix cache" in line], flush=True)
    return restored, answers, log


with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    folder = root / "atomic-paged-v1"
    ids = [(37 * i + 11) % 250 + 1 for i in range(260)]
    a, b = gen(ids + [1, 2, 3]), gen(ids + [4, 5, 6])
    other = gen([(v + 1) % 250 + 1 for v in ids] + [4])
    run(root, "", batch=True)
    used, live, log = run(root, a + b)
    assert used == [0, 260] and "saved 260 tokens to disk" in log and "mounted 260 tokens (CoW)" in log
    saved, = folder.glob("prefix-*.bin")
    assert saved.stat().st_mode & 0o077 == 0
    data = saved.read_bytes()
    used, replies, log = run(root, b + a)
    assert used == [260, 260] and replies == live[::-1] and log.count("loaded 260 tokens from disk") == 1
    assert "mounted 260 tokens (CoW)" in log and "saved 260 tokens" not in log
    saved.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    used, replies, log = run(root, other + a + other)
    assert used == [0, 0, 260] and replies[1] == live[0] and replies[0] == replies[2]
    assert "skipped disk reload" in log and "mounted 260 tokens (CoW)" in log
    assert not list(folder.glob("*.part"))
    print("paged disk prefix: cold restart, CoW remount, bad hash preserved unrelated prefix, batch refused")
