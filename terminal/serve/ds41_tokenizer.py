"""DeepSeek V4.1 Flash 1214 tokenizer for the ds41-r2 HTTP profile."""
from __future__ import annotations

import hashlib
from pathlib import Path


# The input generator for the 1214 package (micro-v2/code/tokenize_tasks.py).
_PINS = {
    "chat_template.jinja": "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910",
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
}


def _read_assets(path: Path) -> dict[str, bytes]:
    assets = {}
    for name, digest in _PINS.items():
        data = (path / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"DeepSeek 1214 SHA-256 mismatch for {path / name}")
        assets[name] = data
    return assets


def validate_assets(path: Path) -> None:
    """Check both files at install time, without importing the inference dependencies."""
    _read_assets(path)


def load(path: Path) -> Tokenizer:
    assets = _read_assets(path)
    try:
        from tokenizers import Tokenizer as HFTokenizer
    except ImportError as exc:
        raise ValueError("DeepSeek 1214 requires the Python package tokenizers==0.22.2") from exc
    return Tokenizer(HFTokenizer.from_buffer(assets["tokenizer.json"]))


class Tokenizer:
    pre = "deepseek41"

    def __init__(self, hf):
        from tools.strata_tokenizer import UNICODE_TO_BYTE

        self._hf = hf
        # Share the official BPE and all its splitting rules. Omit only the added-token
        # matcher when a client quotes a control marker in ordinary text.
        self._plain = type(hf)(hf.model)
        self._plain.normalizer = hf.normalizer
        self._plain.pre_tokenizer = hf.pre_tokenizer
        self._byte_map = UNICODE_TO_BYTE
        self.tokens = [hf.id_to_token(i) for i in range(hf.get_vocab_size())]
        # The role, DSML and thinking markers have special=false in this file. HF
        # still matches them, so the server must protect every added token.
        self._added = hf.get_added_tokens_decoder()
        self.special_tokens = {t.content: i for i, t in self._added.items()}
        self.control_tokens = tuple(self.special_tokens)
        bos = self.special_tokens["<｜begin▁of▁sentence｜>"]
        eos = self.special_tokens["<｜end▁of▁sentence｜>"]
        self.special_ids = {"bos": bos, "eos": eos, "tokenizer.ggml.bos_token_id": bos,
                            "tokenizer.ggml.eos_token_id": eos}

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        if not parse_special:
            return self._plain.encode(text, add_special_tokens=False).ids
        encoded = self._hf.encode(text, add_special_tokens=False)
        if not plain:
            return encoded.ids

        # HF offsets and frontend.unmark_think_literals both count Unicode characters.
        # Keep each unquoted control as a boundary. Encode everything between them
        # together so punctuation and spaces beside a literal can still merge.
        spans = iter(sorted(plain))
        span = next(spans, None)
        ids = []
        pos = 0
        for token, (start, end) in zip(encoded.ids, encoded.offsets):
            if token not in self._added:
                continue
            while span is not None and span[1] <= start:
                span = next(spans, None)
            if span is not None and span[0] < end:
                continue
            if start > pos:
                ids.extend(self._plain.encode(text[pos:start], add_special_tokens=False).ids)
            ids.append(token)
            pos = end
        if pos < len(text):
            ids.extend(self._plain.encode(text[pos:], add_special_tokens=False).ids)
        return ids

    def token_bytes(self, i: int) -> bytes:
        """Detokenizer buffers incomplete UTF-8 bytes between streamed tokens."""
        if not 0 <= i < len(self.tokens):
            raise IndexError(f"token id {i} is outside the vocabulary ({len(self.tokens)})")
        piece = self.tokens[i]
        if i in self._added:
            return piece.encode("utf-8")
        return bytes(self._byte_map[c] for c in piece)

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors=errors)
