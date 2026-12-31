"""Decode the six worker logs in a fresh run directory. No model code runs here."""

import json
from pathlib import Path

from prepare import sha, tokenizer


def main():
    tok = tokenizer()
    runs = {}
    with open("responses.jsonl", "x") as out:
        for phase, tags in [
            ("pilot", ["b40-m", "full-mg", "b40-g"]),
            ("extension", ["b40-h", "full-hm", "b40-m"]),
        ]:
            inputs = Path(phase) / "inputs.jsonl"
            ids = {r["id"]: r for r in map(json.loads, inputs.read_text().splitlines())}
            for tag in tags:
                stem = phase + "/" + tag
                mode = tag.split("-")[0]
                meta = json.loads(Path(stem + ".json").read_text())
                assert meta["inputs"] == sha(inputs.read_bytes())
                with open(stem + ".log") as logs:
                    meta["profile"] = [
                        s.strip()
                        for s in logs
                        if s.startswith(
                            (
                                "DS41_AUTO mode=",
                                "DS41_CONTEXT_LOADED",
                                "strata-poly: DS41 Auto mode=",
                            )
                        )
                    ]
                runs[stem] = meta
                with open(stem + ".jsonl") as raw:
                    for row in map(json.loads, raw):
                        x = ids[row["id"]]
                        assert row["sha"] == x["sha"] and int(row["done"][2]) == len(x["ids"])
                        tokens = row["tokens"]
                        text = tok.decode(
                            tokens[:-1] if tokens[-1:] == [1] else tokens, skip_special_tokens=False
                        )
                        print(json.dumps(dict(mode=mode, id=row["id"], text=text)), file=out)
    Path("runs.json").write_text(json.dumps(runs, indent=2) + "\n")


if __name__ == "__main__":
    main()
