"""Restart a tiny Qwen worker and check automatic prefix persistence and corruption recovery."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run(root, seed=11):
    ids = [((i * 37 + seed) % 250) + 1 for i in range(260)] + list(range(1, 21))
    args = [sys.argv[1], "--model", sys.argv[2], "--serve", "--kv", "q8_0", "--no-draft",
            "--max-context", "512", "--prompt-batch", "32", "--threads", "2",
            "--conversation-cache-mib", "0", "--shared-prefix-mib", "32", "--shared-prefix-dir", str(root)]
    result = subprocess.run(args, text=True, capture_output=True, timeout=60,
                            input="GEN 12 temperature=0 prefix_at=260 " + ",".join(map(str, ids)) + "\nQUIT\n")
    lines = result.stdout.splitlines()
    assert result.returncode == 0 and "shared_prefix_persist=1" in result.stdout, result.stderr
    tokens = [int(x.split()[1]) for x in lines if x.startswith("T ")]
    assert len(tokens) == 12, (lines, result.stderr)
    return int(next(x.split()[1] for x in lines if x.startswith("RESUME "))), tokens, result.stderr


with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    folder = root / "atomic-prefix-v1"
    n, baseline, log = run(root)
    assert n == 0 and "saved 260 tokens to disk" in log, log
    saved, = folder.glob("prefix-*.bin")
    if os.name == "posix":
        assert saved.stat().st_mode & 0o077 == 0
    n, reply, log = run(root)
    assert n == 260 and reply == baseline and "loaded 260 tokens from disk" in log, (n, reply, log)
    data = saved.read_bytes()
    saved.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    n, reply, log = run(root)
    assert n == 0 and reply == baseline and "skipped disk reload" in log, (n, reply, log)
    assert saved.read_bytes() == data
    other = folder / "prefix-0123456789abcdef.bin"
    other.write_bytes(b"foreign cache")
    for seed in range(12, 16):
        n, _, log = run(root, seed)
        assert n == 0 and "saved 260 tokens to disk" in log, log
    assert len(list(folder.glob("prefix-*.bin"))) == 5 and not saved.exists()
    assert other.read_bytes() == b"foreign cache" and not list(folder.glob("*.part"))
    print("disk prefix: restart RESUME 260, checksum fallback 0, both 12/12, 4 entries and foreign file preserved")
