"""Classify GGUF pages in the two diagnostic runs. These models use a single mapped file."""

import struct
from bisect import bisect_right
from functools import lru_cache


@lru_cache
def spans(model):
    with model.open("rb") as f:

        def num(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return f.read(num("Q")).decode()

        def skip(t):
            if t == 8:
                f.seek(num("Q"), 1)
            elif t == 9:
                subtype, n = num("I"), num("Q")
                for _ in range(n):
                    skip(subtype)
            else:
                f.seek([1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][t], 1)

        assert f.read(4) == b"GGUF" and num("I") == 3
        n, m = num("Q"), num("Q")
        alignment = 32
        for _ in range(m):
            key, t = string(), num("I")
            if key == "general.alignment":
                assert t == 4
                alignment = num("I")
            else:
                skip(t)
        tensors = []
        for _ in range(n):
            name = string()
            f.seek(8 * num("I") + 4, 1)
            offset = num("Q")
            group = "other"
            if "per_layer_token_embd" in name:
                group = "ple"
            elif "_exps." in name:
                group = "experts"
            elif name.endswith(("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")):
                group = "ffn"
            tensors.append((offset, group))
        base = (f.tell() + alignment - 1) // alignment * alignment
        return [0] + [base + x for x, _ in sorted(tensors)], ["other"] + [
            y for _, y in sorted(tensors)
        ]


def count_pages(tally, model, offsets, flags):
    starts, names = spans(model)
    for x, b in zip(offsets, flags):
        if b & 1:
            tally[names[bisect_right(starts, x) - 1]] += 1
