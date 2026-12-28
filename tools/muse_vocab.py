"""Build Muse's draft vocabulary from the GGUF tokenizer."""
import argparse
import struct
from pathlib import Path

from muse_prompt import Tokenizer


def select(tokens):
    def norm(word):
        return word.lstrip('Ġ').casefold()

    prefix = 32768
    words = {norm(w) for w in tokens[:prefix]}
    roles = {"assistant", "analysis", "user", "system", "developer", "tool", "final", "commentary"}
    for i, word in enumerate(tokens):
        t = norm(word)
        if (i < prefix or i >= 200000 or t in words or t in roles or t.lstrip("=.:/_-") in words
                or not any(c.isalpha() for c in t.replace("ċ", "").replace("č", ""))):
            yield i


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    tokens = Tokenizer.from_gguf(args.model).tokens
    if len(tokens) != 202048:
        parser.error("expected the Muse 1.5 vocabulary")
    ids = list(select(tokens))
    with args.out.open("xb") as f:
        f.write(struct.pack(f"<{len(ids)}i", *ids))
    print(len(ids))


if __name__ == "__main__":
    main()
