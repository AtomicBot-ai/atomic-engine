"""Post-hoc diagnosis of exceptions only. Does not modify pass@1."""

import json
import sys
from pathlib import Path

from codecheck import clean, decode, human, lines, sandbox, sha, tokenizer

tasks = human()
tok = tokenizer()
for mode in sys.argv[1:] or ["b40", "full"]:
    assert mode in ("b40", "full")
    raw = lines("b40-h.jsonl" if mode == "b40" else "full-hm.jsonl")
    dst = Path(mode + "-imports.jsonl")
    previous = {r["id"]: r for r in lines(dst)} if dst.exists() else {}
    with dst.open("a", buffering=1) as out:
        for i, row in enumerate(lines(mode + "-checks.jsonl")):
            if row["status"] != "exception":
                continue
            assert row["id"] == raw[i]["id"] == "h" + str(i)
            x = tasks[i]
            text = decode(tok, raw[i])
            assert sha(text.encode()) == row["output_sha"]
            code = clean(text)
            original = [s for s in x["prompt"].splitlines() if s.startswith(("from ", "import "))]
            missing = [s for s in original if s not in code.splitlines()]
            if not missing or row["id"] in previous:
                continue
            payload = {k: x[k] for k in ("prompt", "entry_point", "test")}
            payload["code"] = "\n".join(missing + [code])
            verdict = sandbox(payload)
            print(
                json.dumps(dict(id=row["id"], mode=mode, added=missing, status=verdict)), file=out
            )
    print(mode, lines(dst))
