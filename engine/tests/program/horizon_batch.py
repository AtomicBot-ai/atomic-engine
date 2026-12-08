"""Check automatic and manual CUDA Horizon batches on a GPU that fits 1024 rows."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine")
    parser.add_argument("model")
    parser.add_argument("tokens", type=Path)
    parser.add_argument("--context", type=int, default=132096)
    args = parser.parse_args()
    command = [args.engine, "--model", args.model, "--tokens", "@" + str(args.tokens),
               "--max-new", "4", "--max-context", str(args.context), "--threads", "7",
               "--vram-reserve-mib", "2048", "--ple-io", "mmap"]
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, XDG_CACHE_HOME=cache)
        for batch, flags in [(1024, []), (512, ["--prompt-batch", "512"])]:
            result = subprocess.run(command + flags, env=env, capture_output=True, text=True)
            print(result.stderr, result.stdout, flush=True)
            result.check_returncode()
            assert result.stdout.strip() and "generated 4 tokens" in result.stderr
            assert f"selective prefill active at pos=2048 n={batch}" in result.stderr
            assert ("Horizon prompt batch=1024 " in result.stderr) == (not flags)
            assert result.stderr.count("loaded in ") == 1
            assert not list(Path(cache).rglob("horizon-*.txt"))


if __name__ == "__main__":
    main()
