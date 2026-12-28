#!/usr/bin/env python3
"""Print the generation speeds of this report from the raw request files.

    python summary.py          print the medians and check them against results.csv
    python summary.py --write  write results.csv

Standard library only.
"""
import csv
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
FILES = {
    "MXFP4_MOE": {
        "atomic-engine": RUNS / "iteration-2/5090/mx.jsonl",
        "Strata": RUNS / "combined/5090/mx/strata.jsonl",
        "Magnitude": HERE / "mx.jsonl",
        "llama.cpp": RUNS / "combined/5090/mx/llama.jsonl",
    },
    "IQ2_M": {
        "atomic-engine": RUNS / "iteration-2/5090/iq.jsonl",
        "Magnitude": HERE / "iq.jsonl",
        "llama.cpp": RUNS / "combined/5090/iq/llama.jsonl",
    },
}
FIELDS = ["model", "engine", "prompt_tokens", "generation_tps", "requests"]


def rows():
    for model, engines in FILES.items():
        for length in (4096, 512):
            for engine, path in engines.items():
                with open(path, encoding="utf-8") as f:
                    runs = [json.loads(line) for line in f if line.strip()]
                # Magnitude got the prompt as text. One space or comma merged with the newline after it, so it read one token less.
                runs = [r for r in runs if r["n"] in (length, length - 1) and r["generated"] == 128]
                yield {
                    "model": model,
                    "engine": engine,
                    "prompt_tokens": runs[0]["n"],
                    "generation_tps": "%.2f" % median(r["tg_tps"] for r in runs),
                    "requests": len(runs),
                }


def main():
    table = list(rows())
    out = HERE / "results.csv"
    if "--write" in sys.argv:
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    for r in table:
        print("%-10s %-14s %5s input tokens  %7s tokens/s  n=%s" % tuple(r[k] for k in FIELDS))
    with open(out, encoding="utf-8") as f:
        same = [dict(r, requests=str(r["requests"]), prompt_tokens=str(r["prompt_tokens"])) for r in table] == list(csv.DictReader(f))
    print("results.csv matches the raw files" if same else "results.csv DIFFERS from the raw files")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
