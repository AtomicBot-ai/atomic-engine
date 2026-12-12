"""Check external PLE shard discovery before the engine attempts to load weights."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def fixture(path, count):
    # A non-Qwen4 architecture gives a deterministic stop after opening the shards.
    def string(value):
        return struct.pack("<Q", len(value)) + value

    header = struct.pack("<4sIQQ", b"GGUF", 3, 0, 2)
    header += string(b"general.architecture") + struct.pack("<I", 8) + string(b"qwen35moe")
    header += string(b"split.count") + struct.pack("<II", 4, count)
    path.write_bytes(header + bytes(-len(header) % 32))


def check(path, external=True, reached_family=True):
    args = [sys.argv[1], "--model", str(path), "--tokens", "1", "--max-new", "1"]
    if external:
        args += ["--ple-gguf", str(path)]
    result = subprocess.run(args, text=True, capture_output=True, timeout=20)
    assert result.returncode > 0, result.stderr
    assert ("--ple-gguf requires Qwen4" in result.stderr) == reached_family, result.stderr
    if not reached_family:
        assert "-00002-of-" in result.stderr or "GGUF" in result.stderr, result.stderr


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    first = folder / "test-00001-of-00002.gguf"
    fixture(first, 2)
    check(first, external=False, reached_family=False)
    check(first)
    renamed = folder / "renamed.gguf"
    fixture(renamed, 2)
    check(renamed)
    middle = folder / "model-00001-of-00003.gguf"
    fixture(middle, 3)
    check(middle, reached_family=False)
    (folder / "test-00002-of-00002.gguf").write_bytes(b"bad" * 24)
    check(first, reached_family=False)
print("PLE final shard, missing intermediate, corrupt shard and family checks: OK")
