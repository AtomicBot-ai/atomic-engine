"""Run from the release directory. Only inputs.jsonl goes to the inference host."""

import hashlib
import json
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(name, repo, digest):
    f = Path(name)
    if not f.exists():
        urllib.request.urlretrieve("https://huggingface.co/" + repo, f)
    if sha(f.read_bytes()) != digest:
        raise ValueError(name + " hash mismatch")
    return f


def tokenizer():
    f = pinned(
        "tokenizer.json",
        "deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json",
        "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    )
    return Tokenizer.from_file(str(f))


def human():
    data = pinned(
        "human.parquet",
        "datasets/openai/openai_humaneval/resolve/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544/openai_humaneval/test-00000-of-00001.parquet",
        "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6",
    )
    rows = pq.read_table(data).to_pylist()
    result = {int(x["task_id"].split("/")[1]): x for x in rows}
    assert sorted(result) == list(range(164))
    return result


def sample():
    test = pinned(
        "test.parquet",
        "datasets/TIGER-Lab/MMLU-Pro/resolve/b189ec765aa7ed75c8acfea42df31fdae71f97be/data/test-00000-of-00001.parquet",
        "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
    )
    gsm = pinned(
        "gsm.parquet",
        "datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet",
        "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    )
    mm = pq.read_table(test).to_pylist()
    categories = sorted({x["category"] for x in mm})
    assert len(categories) == 14 and len(mm) == 12032
    groups = [
        sorted(
            (x for x in mm if x["category"] == cat),
            key=lambda x: sha(f"micro1214:{x['question_id']}".encode()),
        )
        for cat in categories
    ]
    for j in range(72):
        for k, group in enumerate(groups):
            if 14 * j + k >= 1000:
                break
            x = group[j]
            letters = "ABCDEFGHIJ"[: len(x["options"])]
            choices = "\n".join(f"{letter}. {a}" for letter, a in zip(letters, x["options"]))
            assert letters[x["answer_index"]] == x["answer"]
            prompt = (
                f"Choose the single best answer. Reply with only one uppercase letter ({letters[0]}-{letters[-1]}). "
                f"No explanation.\n\n{x['question']}\n\n{choices}"
            )
            yield f"m{x['question_id']}", x["category"], prompt, x["answer"], letters, 8
    for i, x in sorted(human().items()):
        prompt = (
            "Write a complete standalone Python 3 solution to the following programming problem. "
            "Keep the exact function name and signature. Include all required imports and helper functions. "
            "Return only Python code, without Markdown fences, explanations, examples or tests.\n\n"
            + x["prompt"]
        )
        yield f"h{i}", "HumanEval", prompt, x["entry_point"], "", 1024

    rows = pq.read_table(gsm).to_pylist()
    assert len(rows) == 1319
    for i in sorted(range(len(rows)), key=lambda k: sha(f"gsm1214:{k}".encode()))[:100]:
        x = rows[i]
        number = x["answer"].rsplit("#### ", 1)[1].strip().replace(",", "")
        prompt = (
            "Solve the math problem. Show your work briefly. End with a separate line containing "
            "#### followed by just the numeric answer, with no units.\n\n" + x["question"]
        )
        yield f"g{i}", "GSM8K", prompt, number, "", 384


if __name__ == "__main__":
    tok = tokenizer()
    seen = set()

    records = []
    with open("tasks.jsonl", "w", newline="\n") as key:
        for id, cat, prompt, answer, letters, cap in sample():
            body = tok.encode(prompt, add_special_tokens=False).ids
            assert id not in seen and max(body) < 128803 and len(body) + cap + 4 < 8192
            seen.add(id)
            ids = [0, 128803] + body + [128804, 128822]
            digest = sha(",".join(map(str, ids)).encode())

            records.append(dict(id=id, ids=ids, cap=cap, sha=digest))
            print(
                json.dumps(dict(id=id, category=cat, answer=answer, letters=letters, sha=digest)),
                file=key,
            )
    assert len(seen) == 1264 and len(set(r["sha"] for r in records)) == 1264
    for phase, batch in [
        ("pilot", records[:280] + records[1164:]),
        ("extension", records[1000:1164] + records[280:1000]),
    ]:
        path = Path(phase) / "inputs.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes("".join(json.dumps(row) + "\n" for row in batch).encode())
        print(phase, len(batch), sha(path.read_bytes()))
