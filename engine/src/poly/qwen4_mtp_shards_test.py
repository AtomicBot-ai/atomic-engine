"""Probe automatic CUDA MTP discovery on numbered GGUFs with an external PLE table.

Run with the path to the CUDA strata-poly worker. Only shard headers are
created. Model geometry validation must stop the worker after the probe.
"""
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def string(value):
    return struct.pack("<Q", len(value)) + value


def shard(path, index, count, draft):
    fields = {b"split.no": index, b"split.count": count}
    if not index:
        fields.update({b"general.architecture": b"qwen4exp", b"qwen4exp.block_count": 41,
                       b"qwen4exp.nextn_predict_layers": 1})
    data = struct.pack("<4sIQQ", b"GGUF", 3, int(draft), len(fields))
    for key, value in fields.items():
        data += string(key)
        data += (struct.pack("<I", 8) + string(value) if isinstance(value, bytes)
                 else struct.pack("<II", 4, value))
    if draft:
        data += string(b"blk.40.nextn.eh_proj.weight") + struct.pack("<IQQIQ", 2, 1, 1, 0, 0)
    path.write_bytes(data + bytes(-len(data) % 32 + 32))


def probe(worker, first, external, expected):
    cmd = [worker, "--model", str(first), "--tokens", "1", "--max-new", "1", "--window", "2",
           "--no-basinkv", "--no-adaptive-vram"]
    if external:
        cmd.extend(["--ple-gguf", str(first.parent / "table.gguf")])
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    result = subprocess.run(cmd, text=True, capture_output=True, timeout=20, env=env)
    auto = "Qwen4 CUDA: automatic embedded MTP" in result.stderr
    if result.returncode != 1 or auto != expected:
        raise AssertionError((first.name, external, result.returncode, result.stderr))
    stop = "the GGUF has no qwen4exp.embedding_length" if external else "-00003-of-00003.gguf"
    if stop not in result.stderr:
        raise AssertionError(result.stderr)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        first = folder / "test-00001-of-00003.gguf"
        middle = folder / "test-00002-of-00003.gguf"
        shard(first, 0, 3, False)
        shard(middle, 1, 3, True)
        probe(sys.argv[1], first, True, True)
        probe(sys.argv[1], first, False, False)
        shard(middle, 1, 3, False)
        probe(sys.argv[1], first, True, False)
    print("CUDA automatic MTP, later shard, missing PLE and absent draft checks passed")
