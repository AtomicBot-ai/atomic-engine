"""Recreate inputs.json from the pinned BigCodeBench train split and Muse tokenizer."""
from datetime import date
import hashlib
import json
from pathlib import Path
import sys

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import muse_prompt


class BenchmarkDate(date):
    @classmethod
    def today(cls):
        return date(2026, 12, 28)


def build(model, dataset, length=3584):
    examples_count = {3584: 16, 8192: 48, 32000: 128}[length]
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != "ef54cbf5ba83d031029141f2d4efb990a54f95edcd96ca0c7808fe103822c8b6":
        raise ValueError("Unexpected BigCodeBench split or revision")
    rows = duckdb.execute(
        "SELECT task_id, complete_prompt, canonical_solution FROM read_parquet(?) "
        "ORDER BY CAST(split_part(task_id, '/', 2) AS INTEGER)", [str(dataset)]
    ).fetchall()
    # The GGUF chat template includes today's date. Freeze it for replay.
    muse_prompt.date = BenchmarkDate
    tok, warm, _ = muse_prompt.prepare(model, "Implement a Python function that adds two numbers.", "low")
    requests = [("warm", warm, 32)]
    prefix = "Review the following Python examples.\n"
    marker = tok.encode(prefix)
    examples = tok.encode("".join(p + "\n" + s + "\n\n" for _, p, s in rows[:examples_count]))
    for index in ((764, 760, 885) if length == 3584 else (760,)):
        name, prompt, _ = rows[index]
        assert name == f"BigCodeBench/{index}"
        text = prefix + "Complete this last function. Return only Python code.\n" + prompt
        _, base, _ = muse_prompt.prepare(model, text, "low")
        # Only the preceding examples are cut. Keep the final task and chat delimiters intact.
        pos = next(i + len(marker) for i in range(len(base)) if base[i:i+len(marker)] == marker)
        full = base[:pos] + examples[:length - len(base)] + base[pos:]
        assert len(full) == length
        requests.append((name, full, 500))
    return json.dumps(requests, separators=(",", ":")).encode()


if __name__ == "__main__":
    data = build(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 3584)
    print(hashlib.sha256(data).hexdigest())
    Path("inputs.json").write_bytes(data)
