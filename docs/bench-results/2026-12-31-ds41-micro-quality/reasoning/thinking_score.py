"""Score the fixed 100 matched MMLU-Pro items. Never use reasoning text for extraction."""

import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def lines(f):
    return [json.loads(x) for x in Path(f).read_text().splitlines()]


def interval(values, categories):
    # The sample has 100 tasks, so a net change of one answer equals one percentage point.
    random = np.random.default_rng(1214)
    draws = np.zeros(20000)
    for category in sorted(set(categories)):
        group = values[np.array(categories) == category]
        draws += random.choice(group, (20000, len(group))).sum(axis=1)
    return np.percentile(draws, [2.5, 97.5]).tolist()


def delta(first, second, categories):
    values = np.array(second) - np.array(first)
    gains = int((values == 1).sum())
    losses = int((values == -1).sum())
    n = gains + losses
    return dict(
        delta_pp=int(values.sum()),
        losses=losses,
        gains=gains,
        ci95_pp=interval(values, categories),
        mcnemar_exact=min(
            1.0, 2 * sum(math.comb(n, i) for i in range(min(losses, gains) + 1)) / 2**n
        ),
    )


def main():
    assert (
        hashlib.sha256(Path("tokenizer.json").read_bytes()).hexdigest()
        == "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
    )
    tok = Tokenizer.from_file("tokenizer.json")
    assert (
        hashlib.sha256(Path("reason.jsonl").read_bytes()).hexdigest()
        == "e65bf1c2c2aed6c32a4123c91532867dc8651f9eb4805c6ec623d8046de6ab79"
    )
    inputs = lines("reason.jsonl")
    keys = lines("tasks.jsonl")[:100]
    assert len({k["id"] for k in keys}) == 100
    categories = [k["category"] for k in keys]
    table = [dict(id=k["id"], category=k["category"], answer=k["answer"]) for k in keys]
    summary = {}
    scores = {}
    for mode in ("full", "b40"):
        meta = json.loads(Path(mode + "-reason.json").read_text())
        assert meta["binary"] == "25dbf8e7dd59481aaaf1d30017c97ece649bb00cc75d584d2685ecc514f8d9fe"
        assert meta["inputs"] == hashlib.sha256(Path("reason.jsonl").read_bytes()).hexdigest()
        assert "DS41_CONTEXT_LOADED actual=8192" in meta["profile"]
        assert f"DS41_AUTO mode={mode} verify_swap=0" in meta["profile"]
        records = lines(mode + "-reason.jsonl")
        by_key = {}
        for y, x in zip(records, inputs, strict=True):
            assert y["id"] == x["id"] and y["setting"] == x["setting"] and y["sha"] == x["sha"]
            assert (
                y["done"][5] in ("stop", "length")
                and int(y["done"][8]) == 0
                and int(y["done"][2]) == len(x["ids"])
            )
            assert (
                int(y["done"][1])
                == len(y["final"]) + y["reasoning_tokens"] + int(y["closed"])
                <= 2048
            )
            by_key[y["id"], y["setting"]] = y
        assert len(by_key) == 200
        for setting in ("chat", "thinking"):
            name = mode + "_" + setting
            correct = []
            elapsed = []
            generated = []
            thinking = []
            cutoffs = invalid = closed = 0
            for key, row in zip(keys, table):
                item = by_key[key["id"], setting]
                if setting == "chat":
                    assert key["sha"] == item["sha"]
                tokens = item["final"]
                text = tok.decode(
                    tokens[:-1] if tokens[-1:] == [1] else tokens, skip_special_tokens=False
                )
                match = re.fullmatch(r"\s*([" + key["letters"] + r"])\s*", text)
                stop = item["done"][5] == "stop"
                if setting == "thinking" and not item["closed"]:
                    assert not tokens
                pred = match[1] if match else ""
                correct.append(int(stop and pred == key["answer"]))
                generated.append(int(item["done"][1]))
                elapsed.append(item["seconds"])
                thinking.append(item["reasoning_tokens"])
                closed += int(item["closed"])
                cutoffs += int(not stop)
                invalid += int(stop and not pred)
                row.update(
                    {
                        name + "_pred": pred,
                        name + "_ok": correct[-1],
                        name + "_finish": item["done"][5],
                        name + "_n": generated[-1],
                        name + "_reasoning_n": thinking[-1],
                    }
                )
            scores[name] = correct
            summary[name] = dict(
                correct=sum(correct),
                cutoffs=cutoffs,
                invalid_stops=invalid,
                closed_reasoning=closed,
                mean_tokens=statistics.mean(generated),
                mean_reasoning=statistics.mean(thinking),
                mean_seconds=round(statistics.mean(elapsed), 3),
            )
    for a, b in [
        ("full_chat", "b40_chat"),
        ("full_thinking", "b40_thinking"),
        ("full_chat", "full_thinking"),
        ("b40_chat", "b40_thinking"),
    ]:
        summary[b + " minus " + a] = delta(scores[a], scores[b], categories)
        valid = [
            r for r in table if all(r[m + "_finish"] == "stop" and r[m + "_pred"] for m in (a, b))
        ]
        summary[b + " minus " + a]["both_valid"] = {
            "n": len(valid),
            a: sum(r[a + "_ok"] for r in valid),
            b: sum(r[b + "_ok"] for r in valid),
        }
    effects = (
        np.array(scores["b40_thinking"])
        - np.array(scores["full_thinking"])
        - np.array(scores["b40_chat"])
        + np.array(scores["full_chat"])
    )
    summary["change in B40 minus Full with thinking"] = dict(
        delta_pp=int(effects.sum()), ci95_pp=interval(effects, categories)
    )
    with open("thinking.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    Path("thinking.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
