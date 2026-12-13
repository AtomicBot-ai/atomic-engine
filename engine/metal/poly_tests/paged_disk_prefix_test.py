"""One paged Metal worker at a time, using a synthetic Qwen3.5 MoE GGUF."""
from pathlib import Path
import subprocess
import sys
import threading
import tempfile


def gen(ids, at=260):
    return f"GEN 12 temperature=0 prefix_at={at} " + ",".join(map(str, ids)) + "\n"


def command(root):
    args = [sys.argv[1], "--model", sys.argv[2], "--serve", "--kv", "fp16", "--no-draft", "--no-graphs",
            "--max-context", "1024", "--prompt-batch", "32", "--threads", "2", "--conversation-cache-mib", "0",
            "--basinkv-index", "quest", "--basinkv-resident", "256", "--basinkv-kv-quant", "int8",
            "--basinkv-paged", "--basinkv-hot-quant", "q8_0", "--eos-ids", "2147483647",
            "--shared-prefix-mib", "32", "--shared-prefix-dir", str(root)]
    return args


def run(root, requests):
    args = command(root)
    result = subprocess.run(args, text=True, capture_output=True, timeout=45, input=requests + "QUIT\n")
    log = result.stderr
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


def overlap(root, first, second, expected, resume):
    # Keep a different, compressed history alive while the lead pool
    # imports the second prefix. QUIT before BDONE would cancel both.
    args = command(root) + ["--batch", "2"]
    with tempfile.TemporaryFile(mode="w+") as log, subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True) as worker:
        timer = threading.Timer(45, worker.kill)
        timer.start()
        try:
            worker.stdin.write(first.replace("GEN ", "BGEN 0 ") + second.replace("GEN ", "BGEN 1 "))
            worker.stdin.flush()
            reused, admitted, done = [], [], set()
            answers = [[], []]
            for line in worker.stdout:
                row = line.split()
                if not row:
                    continue
                assert row[0] not in ("ERR", "SERR", "FATAL"), line
                if row[0] == "RESUME":
                    reused.append(int(row[1]))
                elif row[0] == "T":
                    answers[len(admitted)].append(int(row[1]))
                elif row[0] == "BADM":
                    assert not done and row[2] == "1", line
                    admitted.append(int(row[1]))
                elif row[0] == "BT":
                    answers[int(row[1])].append(int(row[2]))
                elif row[0] == "BDONE":
                    assert row[2:4] == ["12", "length"], line
                    done.add(int(row[1]))
                    if len(done) == 2:
                        break
            assert admitted == [0, 1] and done == {0, 1}, (admitted, done)
            worker.stdin.write("QUIT\n")
            worker.stdin.flush()
            assert worker.wait(timeout=10) == 0
            log.seek(0)
            diag = log.read()
            assert reused == [0, resume] and answers == expected, (reused, answers, diag)
            assert ("loaded 260 tokens from disk" if resume else "skipped disk reload") in diag, diag
            print("live neighbour matched, second slot reused", resume)
        finally:
            timer.cancel()
            if worker.poll() is None:
                worker.kill()


with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    folder = root / "atomic-paged-v1"
    ids = [(37 * i + 11) % 250 + 1 for i in range(260)]
    a, b = gen(ids + [1, 2, 3]), gen(ids + [4, 5, 6])
    other = gen([(v + 1) % 250 + 1 for v in ids] + [4])
    used, live, log = run(root, a + b)
    assert used == [0, 260] and "saved 260 tokens to disk" in log and "mounted 260 tokens (CoW)" in log
    saved, = folder.glob("prefix-*.bin")
    assert saved.stat().st_mode & 0o077 == 0
    data = saved.read_bytes()
    used, replies, log = run(root, b + a)
    assert used == [260, 260] and replies == live[::-1] and log.count("loaded 260 tokens from disk") == 1
    assert "mounted 260 tokens (CoW)" in log and "saved 260 tokens" not in log
    # Do not let the first slot write a different prefix during the import.
    unrelated = other.replace("prefix_at=260 ", "")
    _, baseline, _ = run(root, unrelated)
    overlap(root, unrelated, b, [baseline[0], live[1]], 260)
    broken = data[:-1] + bytes([data[-1] ^ 1])
    saved.write_bytes(broken)
    overlap(root, unrelated, b, [baseline[0], live[1]], 0)
    saved.write_bytes(broken)
    used, replies, log = run(root, other + a + other)
    assert used == [0, 0, 260] and replies[1] == live[0] and replies[0] == replies[2]
    assert "skipped disk reload" in log and "mounted 260 tokens (CoW)" in log
    assert not list(folder.glob("*.part"))
    print("paged disk prefix: cold restart, CoW remount, bad hash preserved unrelated prefix, batch neighbour preserved")
