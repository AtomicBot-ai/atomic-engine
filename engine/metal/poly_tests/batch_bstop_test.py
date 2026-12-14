"""Batch cancellations apply to the active or admitting request, and idle slots discard stale stops."""
import os
import queue
import subprocess
import sys
import tempfile
import threading

exe, model = sys.argv[1:3]
extra = sys.argv[3:] or ["--no-draft"]
LONG = [((i * 37 + 11) % 250) + 1 for i in range(300)]   # read in pieces of 32: the BSTOP lands mid-admission
SHORT = [((i * 13 + 3) % 250) + 1 for i in range(12)]


def fmt(ids):
    return ",".join(str(t) for t in ids)


def session(commands, n_end):
    """Writes `commands` at once, waits for `n_end` requests to end (BDONE, or BADM <slot> 0), then QUIT."""
    env = dict(os.environ, STRATA_FREEZE_EXPERTS="1")
    cmd = [exe, "--model", model, "--serve", "--max-context", "512", "--prompt-batch", "32", "--threads", "2",
           "--batch", "2", "--conversation-cache-mib", "0", "--conversation-cache-min-free-mib", "0", *extra]
    log = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1,
                            env=env)
    lines = queue.Queue()

    def reader():
        for line in proc.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    out = []
    try:
        proc.stdin.write(commands)
        proc.stdin.flush()
        ended = 0
        while ended < n_end:
            line = lines.get(timeout=90)
            if line is None:
                log.seek(0)
                raise AssertionError(f"engine ended early; saw {out}\n{log.read()}")
            assert not line.startswith("ERR"), f"unexpected {line}; saw {out}"
            out.append(line)
            if line.startswith("BDONE ") or (line.startswith("BADM ") and line.split()[2] == "0"):
                ended += 1
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        assert proc.wait(timeout=60) == 0, f"rc={proc.returncode}"
        while (line := lines.get(timeout=30)) is not None:
            out.append(line)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()
    return [l for l in out if not l.startswith(("SESSION ", "PP ", "RESUME "))]


def ends(out):
    """(slot, produced, finish) of each BDONE, and (slot, 1, 'admitted-only') for a BADM <slot> 0."""
    res = []
    for l in out:
        p = l.split()
        if p[0] == "BDONE":
            res.append((int(p[1]), int(p[2]), p[3]))
        elif p[0] == "BADM" and p[2] == "0":
            res.append((int(p[1]), 1, "admitted-only"))
    return res


# 1) A BSTOP right behind its BGEN reaches the engine while the long prompt is read: the request stops
#    (cancel) long before its 64 tokens.
out = session(f"BGEN 0 64 temperature=0 {fmt(LONG)}\nBSTOP 0\n", 1)
(slot, produced, fin), = ends(out)
assert slot == 0 and fin in ("cancel", "admitted-only") and produced < 64, out

# 2) A request that ends in its admission (max_new 1), then a late BSTOP for it, then the next request in that slot
#    while slot 1 reads a long prompt: the next request runs to its length.
out = session(f"BGEN 0 1 temperature=0 {fmt(SHORT)}\nBSTOP 0\nBSTOP 7\nBSTOP -1\n"
              f"BGEN 1 4 temperature=0 {fmt(LONG)}\nBGEN 0 16 temperature=0 {fmt(SHORT)}\nBSTOP broken\n", 3)
got = ends(out)
assert got[0] == (0, 1, "admitted-only"), out
assert (0, 16, "length") in got[1:], f"a stale BSTOP stopped the next request in its slot: {out}"
assert (1, 4, "length") in got[1:], out

# 3) The same without anything in between: BGEN, its request ends, late BSTOP, next BGEN in the slot.
out = session(f"BGEN 0 1 temperature=0 {fmt(SHORT)}\nBSTOP 0\nBGEN 0 16 temperature=0 {fmt(SHORT)}\n", 2)
assert ends(out) == [(0, 1, "admitted-only"), (0, 16, "length")], out
