"""A greedy MoE request must survive a repeat and an intervening prompt."""
import subprocess
import sys
import tempfile

exe, model = sys.argv[1:3]
mtp = "--mtp" in sys.argv[3:]
prompt = ",".join(map(str, range(1, 65)))
other = ",".join(map(str, range(89, 119)))

with tempfile.TemporaryFile(mode="w+") as log:
    p = subprocess.Popen([exe, "--serve", "--deterministic", "--model", model,
                          "--threads", "2", "--max-context", "128", "--prompt-batch", "32",
                          "--prompt-cache-every", "32", "--eos-ids", "2147483647", "--no-grammar"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)

    def until(prefix):
        result = []
        for line in p.stdout:
            result.append(line.strip())
            if line.startswith(prefix):
                return result
            assert not line.startswith(("ERR", "BAD")), line
        log.seek(0)
        raise AssertionError(log.read())

    def generate(ids, reused=0):
        print("GEN 8 temperature=0 " + ids, file=p.stdin, flush=True)
        lines = until("DONE ")
        done = lines[-1].split()
        assert done[1] == "8" and int(done[8]) == reused, done
        assert int(done[14]) == len(ids.split(",")) - reused, done
        if not mtp:
            assert done[7] == "0", done
        tokens = [line for line in lines if line.startswith("T ")]
        assert len(tokens) == 8
        return tokens, done[6:8]

    try:
        info = next(line for line in until("READY ") if line.startswith("INFO "))
        assert "deterministic=1" in info and "vram_elastic=0" in info, info
        expected = generate(prompt)
        assert generate(prompt, 63) == expected
        # Same final read shape, different last token. A longer input must
        # discard the short final batch, even when its first 64 IDs match.
        last = prompt.rsplit(",", 1)[0] + ",88"
        changed = generate(last, 63)
        extended = generate(last + ",89,90", 32)
        generate(other)
        assert generate(last + ",89,90") == extended
        assert generate(last, 32) == changed
        print("GEN 8 temperature=0.5 " + prompt, file=p.stdin, flush=True)
        assert "temperature=0" in until("ERR ")[-1]
        generate(other)
        assert generate(prompt) == expected
        print("QUIT", file=p.stdin, flush=True)
        assert p.wait(timeout=15) == 0
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
