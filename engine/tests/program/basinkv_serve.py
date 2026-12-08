"""Focused CUDA Qwen4 session check. Supply the executable, GGUF and CSV token fixture."""
import argparse
import contextlib
import pathlib
import subprocess
import tempfile


@contextlib.contextmanager
def server(args):
    with subprocess.Popen(
        [args.engine, "--model", args.model, "--serve", "--max-context", "9216",
         "--threads", "7", "--vram-reserve-mib", "1536", "--ple-io", "mmap",
         "--prompt-cache", "6", "--conversation-cache-mib", "1536",
         "--conversation-cache-min-tokens", "1"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as proc:
        def reply(command, end, stop=False):
            if command:
                print(command, file=proc.stdin, flush=True)
            result = []
            for line in proc.stdout:
                fields = line.split()
                if not fields:
                    continue
                result.append(fields)
                if fields[0] == end:
                    print(*fields, flush=True)
                    return result
                if fields[0] in ("ERR", "FATAL", "SERR"):
                    raise RuntimeError(line)
                if stop and fields[0] == "RESUME":
                    print("STOP", file=proc.stdin, flush=True)
            raise RuntimeError("unexpected server exit")

        try:
            reply(None, "READY")
            yield reply
        finally:
            if proc.poll() is None:
                print("QUIT", file=proc.stdin, flush=True)
                proc.stdin.close()
                if proc.wait(timeout=30):
                    raise RuntimeError("server failed on exit")


def generate(reply, ids, count=20, turn=-1, stop=False):
    lines = reply(f"GEN {count} temperature=0 turn_at={turn} " + ",".join(map(str, ids)), "DONE", stop)
    reused = int(next(row[1] for row in lines if row[0] == "RESUME"))
    if stop:
        assert lines[-1][5] == "cancel", lines[-1]
    return reused, [int(row[1]) for row in lines if row[0] == "T"]


def check(args, folder):
    ids = list(map(int, pathlib.Path(args.tokens).read_text().strip().split(",")))
    assert len(ids) >= 8200
    a, b = ids[:4101], ids[5000:8083]
    assert a[0:32] != b[0:32]
    path = folder / "chat.bin"
    with server(args) as reply:
        # Session files retain the last two marks before the end. Put the
        # turn after the periodic checkpoint at 4096 so it survives SAVE.
        reused, answer = generate(reply, a, turn=4097)
        assert not reused and answer
        saved = int(reply("SAVE " + str(path), "SAVED")[-1][1])
        follow = a + answer + ids[4200:5300]
        reused, expected = generate(reply, follow)
        assert reused == saved and expected
        # A different conversation must not inherit the first one's state.
        other, unrelated = generate(reply, b)
        assert not other and unrelated
        parked, again = generate(reply, follow)
        assert parked > 2048 and again == expected, (parked, again, expected)
        # Rewind to an unfinished four-key group and an open INT8 block.
        branch = a[:4097] + ids[5700:6101]
        assert branch[4097] != a[4097]
        at, branched = generate(reply, branch)
        assert at == 4097 and branched
    with server(args) as reply:
        assert int(reply("RESTORE " + str(path), "RESTORED")[-1][1]) == saved
        assert generate(reply, follow) == (saved, expected)
        assert generate(reply, branch) == (4097, branched)
        # A cancelled read must not poison the next request.
        generate(reply, ids[:8200], stop=True)
        assert generate(reply, b)[1] == unrelated
        with path.open("r+b") as f:
            f.seek(-1, 2)
            last = f.read(1)[0]
            f.seek(-1, 2)
            f.write(bytes([last ^ 1]))
        reply("RESTORE " + str(path), "SERR")
        assert generate(reply, b)[1] == unrelated
    print("BasinKV continuation, parking, rewind, restart, cancellation and damaged session passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "model", "tokens"):
        parser.add_argument(name)
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args(), pathlib.Path(tmp))
