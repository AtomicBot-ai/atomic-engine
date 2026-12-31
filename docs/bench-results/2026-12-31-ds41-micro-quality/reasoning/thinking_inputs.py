"""Generate a fixed paired subset from the parent report's pilot/inputs.jsonl."""

import hashlib
import json
import urllib.request
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def prepare():
    path = Path("chat_template.jinja")
    if not path.exists():
        urllib.request.urlretrieve(
            "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/1589ebaad349c28fa53ee02584ff0b48c1728522/chat_template.jinja",
            path,
        )
    assert (
        sha(path.read_bytes()) == "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910"
    )
    template = ImmutableSandboxedEnvironment().from_string(path.read_text())
    assert (
        sha(Path("tokenizer.json").read_bytes())
        == "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
    )
    tok = Tokenizer.from_file("tokenizer.json")
    pilot = Path("pilot/inputs.jsonl")
    assert (
        sha(pilot.read_bytes())
        == "7a69df7f0f3e73ff78ed0c95b98c04416c029d30e34eae2c78c4be104c3c4273"
    )
    rows = []
    for n, line in enumerate(pilot.read_text().splitlines()[:100]):
        x = json.loads(line)
        user = tok.decode(x["ids"][2:-2], skip_special_tokens=False)
        modes = ["chat", "thinking"]
        if n % 2:
            modes.reverse()
        for setting in modes:
            s = template.render(
                messages=[dict(role="user", content=user)],
                thinking_mode=setting,
                reasoning_effort=75,
                add_generation_prompt=True,
            )
            ids = tok.encode(s, add_special_tokens=False).ids
            assert ids[-2:] == [128804, 128821 if setting == "thinking" else 128822]
            if setting == "chat":
                assert ids == x["ids"]
            else:
                assert ids[ids.index(128803) : -1] == x["ids"][1:-1]
            rows.append(
                dict(
                    id=x["id"],
                    setting=setting,
                    ids=ids,
                    cap=2048,
                    sha=sha(",".join(map(str, ids)).encode()),
                )
            )
    path = Path("reason.jsonl")
    path.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())
    print(len(rows), sha(path.read_bytes()))


if __name__ == "__main__":
    prepare()
