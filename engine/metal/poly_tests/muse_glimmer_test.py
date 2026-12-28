"""Check the Metal worker against a tiny independent Muse Glimmer graph.

Run with Python, gguf and NumPy. No pretrained weights are needed.
"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

import gguf
import numpy as np


DIM, HEADS, KV, WIDTH, FF, VOCAB = 128, 4, 2, 256, 512, 128
WINDOW, EPS, BASE, SCALE, CAP = 11, 1e-5, 10000., .85, 2.5


def fixture(path, layers=2, predictable=False):
    rng = np.random.default_rng(92)
    writer = gguf.GGUFWriter(path, "muse-glimmer")
    writer.add_block_count(layers)
    writer.add_context_length(256)
    writer.add_embedding_length(WIDTH)
    writer.add_feed_forward_length(FF)
    writer.add_head_count(HEADS)
    writer.add_head_count_kv(KV)
    writer.add_key_length(DIM)
    writer.add_value_length(DIM)
    writer.add_sliding_window(WINDOW)
    writer.add_sliding_window_pattern([i % 2 == 0 for i in range(layers)])
    writer.add_rope_freq_base(BASE)
    writer.add_float32("muse-glimmer.attention.layer_norm_rms_epsilon", EPS)
    writer.add_logit_scale(SCALE)
    writer.add_float32("muse-glimmer.final_logit_softcapping", CAP)
    weights = {}

    def add(key, *shape):
        value = rng.standard_normal(shape).astype(np.float32)
        value = 1 + .1 * value if len(shape) == 1 else value * (.7 / np.sqrt(float(shape[1])))
        if predictable:
            # Preserve a positive residual and give token 7 an unambiguous lead.
            if key == "token_embd":
                value.fill(1)
            if key.endswith(("attn_output", "ffn_down")):
                value.fill(0)
            if key == "output":
                value.fill(0)
                value[7].fill(1)
        weights[key] = value.astype(np.float32)
        # AtomicChat keeps the two trailing GGML dimensions even on a matrix.
        data = weights[key]
        writer.add_tensor(key + ".weight", data.reshape((1,) * (4 - data.ndim) + data.shape))

    add("token_embd", VOCAB, WIDTH)
    add("output_norm", WIDTH)
    add("output", VOCAB, WIDTH)
    for layer in range(layers):
        prefix = f"blk.{layer}."
        for name in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            add(prefix + name, WIDTH)
        for name in ("attn_q_norm", "attn_k_norm"):
            add(prefix + name, DIM)
        for name in ("attn_q", "attn_gate"):
            add(prefix + name, HEADS * DIM, WIDTH)
        for name in ("attn_k", "attn_v"):
            add(prefix + name, KV * DIM, WIDTH)
        add(prefix + "attn_output", WIDTH, HEADS * DIM)
        for name in ("ffn_gate", "ffn_up"):
            add(prefix + name, FF, WIDTH)
        add(prefix + "ffn_down", WIDTH, FF)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return weights


def norm(x, eps=EPS):
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + eps)


def draft_fixture(path, predictable=False):
    rng = np.random.default_rng(42)
    writer = gguf.GGUFWriter(path, "dflash")
    writer.add_block_count(5)
    writer.add_embedding_length(WIDTH)
    writer.add_feed_forward_length(FF)
    writer.add_head_count(HEADS)
    writer.add_head_count_kv(1)
    writer.add_key_length(DIM)
    writer.add_value_length(DIM)
    writer.add_bool("dflash.attention.causal", False)
    writer.add_rope_freq_base(BASE)
    writer.add_float32("dflash.attention.layer_norm_rms_epsilon", EPS)
    writer.add_block_size(16)
    for name, value in [("conv_kernel_size", 2), ("conv_group_size", 16),
                        ("selector_rank", 256), ("selector_top_k", 16)]:
        writer.add_uint32("dflash." + name, value)
    writer.add_target_layers([1, 2, 3, 4, 5])
    writer.add_sliding_window(WINDOW)
    writer.add_sliding_window_pattern([True] * 5)
    writer.add_mask_token_id(VOCAB-1)

    def mat(key, rows, width):
        q = gguf.GGMLQuantizationType.Q4_0
        w = rng.standard_normal((rows, width)).astype(np.float32) * np.float32(.5 / np.sqrt(width))
        if predictable and (key.startswith("selector_") or key.endswith(("attn_output", "ffn_down"))):
            w.fill(0)
        writer.add_tensor(key + ".weight", gguf.quantize(w, q), raw_dtype=q)

    def scale(key, width):
        writer.add_tensor(key + ".weight", np.ones(width, np.float32))

    mat("fc", WIDTH, 5 * WIDTH)
    scale("enc.output_norm", WIDTH)
    scale("output_norm", WIDTH)
    mat("selector_hidden", 256, WIDTH)
    for key in ("selector_predecessor", "selector_successor"):
        mat(key, VOCAB, 256)
    for i in range(5):
        b = f"blk.{i}."
        for name in ("attn", "ffn"):
            scale(b + name + "_norm", WIDTH)
            mat(b + name + "_conv_proj", WIDTH // 4, WIDTH)
            writer.add_tensor(b + name + "_conv_base", np.ones((2, 2, WIDTH), np.float32))
        mat(b + "attn_q", HEADS*DIM, WIDTH)
        mat(b + "attn_output", WIDTH, HEADS*DIM)
        for name in ("q", "k"):
            scale(b + "attn_" + name + "_norm", DIM)
        for name in ("k", "v"):
            mat(b + "attn_" + name, DIM, WIDTH)
        for name in ("gate", "up"):
            mat(b + "ffn_" + name, FF, WIDTH)
        mat(b + "ffn_down", WIDTH, FF)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def check_draft(engine, tmp, predictable):
    target, draft = Path(tmp) / "target.gguf", Path(tmp) / "draft.gguf"
    fixture(target, 6, predictable)
    draft_fixture(draft, predictable)
    ids = [(17*i + 3) % VOCAB for i in range(35)]
    common = [engine, "--model", str(target), "--max-context", "128", "--prompt-batch", "32",
              "--tokens", ",".join(map(str, ids)), "--max-new", "12", "--lookup", "0"]
    def run(*extra):
        result = subprocess.run(common + list(extra), text=True, capture_output=True, timeout=120)
        if result.returncode:
            raise RuntimeError(result.stderr[-2000:])
        return result

    plain = run("--no-draft", "--window", "1")
    assisted = run("--draft-model", str(draft), "--window", "8")
    assert len(plain.stdout.strip().split(",")) == 12, plain.stderr[-1200:]
    assert assisted.stdout == plain.stdout, (plain.stdout, assisted.stdout)
    guesses = re.search(r"(\d+) of (\d+) guessed tokens right", assisted.stderr)
    assert guesses and int(guesses[2]) > 0, assisted.stderr[-1200:]
    if predictable:
        assert int(guesses[1]) > 0, assisted.stderr[-1200:]
    else:
        assert int(guesses[1]) < int(guesses[2]), assisted.stderr[-1200:]
    print("DFlash2 matched 12 greedy tokens,", guesses[0])


def mm(x, y):
    # Use the scalar contraction for an independent reference, including batched attention.
    return np.einsum("...ik,...kj->...ij", x, y, optimize=False)


def reference(w, ids):
    x = norm(w["token_embd"][ids])
    n = len(ids)
    pos = np.arange(n)
    angles = pos[:, None, None] * BASE ** (-np.arange(0, DIM, 2) / DIM)
    c, s = np.cos(angles), np.sin(angles)
    for layer in range(2):
        def weight(name):
            return w[f"blk.{layer}.{name}"]
        a = norm(x) * weight("attn_norm")

        def heads(name):
            y = (mm(a, weight("attn_" + name).T)).reshape(n, -1, DIM)
            if name != "v":
                y = norm(y) * weight("attn_" + name + "_norm")
                if layer == 0:
                    u, v = y[..., ::2], y[..., 1::2]
                    y = np.stack((u*c - v*s, u*s + v*c), axis=-1).reshape(y.shape)
            return y.transpose(1, 0, 2)

        q = heads("q")
        k, v = [np.repeat(heads(name).astype(np.float16).astype(np.float32), HEADS // KV, axis=0)
                for name in ("k", "v")]
        scores = mm(q, k.transpose(0, 2, 1)) / np.sqrt(DIM)
        distance = pos[:, None] - pos
        scores[:, (distance < 0) | ((layer == 0) & (distance >= WINDOW))] = -np.inf
        prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
        att = mm(prob / prob.sum(axis=-1, keepdims=True), v).transpose(1, 0, 2).reshape(n, -1)
        gated = att / (1 + np.exp(-(mm(a, weight("attn_gate").T))))
        x = x + norm(mm(gated, weight("attn_output").T), 1e-8) * weight("post_attention_norm")
        b = norm(x) * weight("ffn_norm")
        g = mm(b, weight("ffn_gate").T)
        hidden = g / (1 + np.exp(-g)) * (mm(b, weight("ffn_up").T))
        x = x + norm(mm(hidden, weight("ffn_down").T), 1e-8) * weight("post_ffw_norm")
    logits = mm(norm(x[-1:]) * w["output_norm"], w["output"].T)[0]
    prob = np.exp(CAP * np.tanh(SCALE * logits / CAP))
    return prob / prob.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("--draft-only", action="store_true")
    parser.add_argument("--accept", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if args.draft_only:
            return check_draft(args.engine, tmp, args.accept)
        path = Path(tmp) / "mini.gguf"
        weights = fixture(path)
        ids = [(17*i + 3) % VOCAB for i in range(75)]
        run = subprocess.run([args.engine, "--model", str(path), "--max-context", "256",
                              "--prompt-batch", "32", "--no-draft", "--tokens", ",".join(map(str, ids)),
                              "--max-new", "3", "--top-probs", str(VOCAB)], capture_output=True,
                             text=True, timeout=120)
        if run.returncode:
            raise RuntimeError(run.stderr[-2000:])
        lines = [line for line in run.stderr.splitlines() if line.startswith("top ")]
        assert len(lines) == 3, run.stderr[-1200:]
        for line in lines:
            ref = reference(weights, ids)
            actual = np.zeros(VOCAB)
            for pair in line.split()[1:]:
                token, p = pair.split(":")
                actual[int(token)] = float(p)
            print("context", len(ids), "max probability error", np.max(np.abs(actual - ref)))
            np.testing.assert_allclose(actual, ref, rtol=.015, atol=.0001)
            assert actual.argmax() == ref.argmax()
            ids.append(int(ref.argmax()))


if __name__ == "__main__":
    main()
