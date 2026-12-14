"""Metal poly defaults, setup flags and header-only memory estimates (no model payload reads)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

from tools.gguf_reader import GGUFFile

Q8_FAMILIES = frozenset({"qwen36", "ornith", "tiel", "minicpmv"})


def add_arguments(parser):
    parser.add_argument("--metal-optimize", action="store_true", default=None,
                        help="enable optimized strata-poly Metal kernels (default)")
    parser.add_argument("--no-metal-optimize", dest="metal_optimize", action="store_false", default=None,
                        help="disable optimized strata-poly Metal kernels")
    parser.add_argument("--metal-memory", choices=("legacy", "balanced"), default=None,
                        help="strata-poly memory policy (default balanced); omitted keeps a saved setting")
    parser.add_argument("--poly-kv", choices=("fp16", "q8_0"), default=None,
                        help="strata-poly KV override; default Q8 for compatible Qwen35MoE models, otherwise FP16")
    parser.add_argument("--no-draft", action="store_true", default=False,
                        help="disable the draft model or draft block (saved as \"mtp\": false until --mtp on)")


def requested(a):
    return any(getattr(a, key, None) is not None for key in ("metal_optimize", "metal_memory", "poly_kv")) or bool(
        getattr(a, "no_draft", False))


def validate(a, poly_families):
    if requested(a) and a.family not in poly_families:
        raise ValueError("--metal-optimize, --no-metal-optimize, --metal-memory, --poly-kv and --no-draft require a strata-poly --family")
    if getattr(a, "poly_kv", None) == "q8_0" and a.family not in Q8_FAMILIES:
        raise ValueError("--poly-kv q8_0 requires qwen36, ornith, tiel or minicpmv (Qwen35MoE)")


def read_config(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def flag_value(args, flag, default=None):
    for i, value in enumerate(args):
        if value == flag and i + 1 < len(args):
            return args[i + 1]
        if value.startswith(flag + "="):
            return value[len(flag) + 1:]
    return default


def saved_kv(previous, old):
    """Discard only an unchanged setup-generated KV flag. Metal chooses from the GGUF at load."""
    kv = flag_value(previous, "--kv")
    written = old.get("args_written")
    user = old.get("user_args", [])
    if not isinstance(user, list) or not all(isinstance(v, str) for v in user):
        return kv
    user_kv = flag_value(user, "--kv")
    if not isinstance(written, list) or not all(isinstance(v, str) for v in written):
        return user_kv or kv
    if kv != flag_value(written, "--kv"):
        return kv  # hand-edited or removed
    if user_kv is not None:
        return user_kv
    return None if old.get("poly_auto_kv") is True else kv


def kv_header_error(headers, kv):
    """Match the Q8 layout accepted by the Atomic Metal auto selector in Engine::load()."""
    if kv != "q8_0":
        return None
    meta = headers[0].metadata if headers else {}
    if meta.get("general.architecture") == "qwen35moe":
        heads, key, value = (meta.get("qwen35moe.attention." + field)
                             for field in ("head_count_kv", "key_length", "value_length"))
        if all(type(v) is int and v > 0 for v in (heads, key, value)) and key % 32 == 0 and key == value:
            return None
    return "--poly-kv q8_0 requires a verified Qwen35MoE GGUF header with equal K/V lengths divisible by 32"


def apply_options(args, a, old):
    """Only these new controls survive a setup rerun; other setup rules stay unchanged."""
    previous = old.get("args", [])
    if not isinstance(previous, list) or not all(isinstance(x, str) for x in previous):
        previous = []
    optimize = getattr(a, "metal_optimize", None)
    if optimize is None:
        optimize = True
        for flag in previous:
            if flag in ("--metal-optimize", "--no-metal-optimize"):
                optimize = flag == "--metal-optimize"
    args.append("--metal-optimize" if optimize else "--no-metal-optimize")
    for attr, flag in (("metal_memory", "--metal-memory"), ("poly_kv", "--kv")):
        value = getattr(a, attr, None)
        if value is None:
            value = saved_kv(previous, old) if attr == "poly_kv" else flag_value(previous, flag, "balanced")
        if value is not None:
            args.extend((flag, str(value)))


def read_headers(paths):
    """Unknown geometry is reported, never replaced by a catalog-size guess."""
    try:
        return [GGUFFile(Path(path)) for path in paths], None
    except (OSError, ValueError, KeyError, struct.error, OverflowError) as e:
        return [], f"GGUF header unavailable ({type(e).__name__})"


def _estimate_inkling(result, meta, context, kv, memory, slots, prompt_batch):
    """Match Inkling2::load_geometry and alloc_caches. The separate drafter is excluded."""
    arch = result["architecture"]
    result["reason"] = "Inkling 2 KV geometry incomplete"

    def number(*keys):
        for key in keys:
            if arch + "." + key in meta:
                value = meta[arch + "." + key]
                return value if type(value) is int and value > 0 else None
        return None

    blocks = number("block_count")
    start = number("loop.start", "loop.core_start")
    end = number("loop.end", "loop.core_end")
    passes = number("loop.count", "num_loops")
    window = number("attention.sliding_window")
    dim = number("attention.key_length")
    pattern = meta.get(arch + ".attention.sliding_window_pattern")
    if (not all((blocks, start, end, passes, window)) or not 2 <= passes <= 8 or start >= end
            or dim not in (64, 128) or number("attention.value_length") != dim
            or type(prompt_batch) is not int or prompt_batch <= 0
            or not isinstance(pattern, list) or len(pattern) != blocks
            or not all(isinstance(v, int) for v in pattern)):
        return result

    # Unsloth records visits, the original format records layers. Each pass has its own cache.
    core = end - start
    expanded = arch == "inkling2"
    layers = blocks - (passes - 1) * core if expanded else blocks
    if end > layers:
        return result
    sliding = [bool(v) for v in pattern]
    if expanded:
        if sliding[start:start + core * passes] != sliding[start:end] * passes:
            return result
    else:
        sliding = sliding[:start] + sliding[start:end] * passes + sliding[end:]

    heads = meta.get(arch + ".attention.head_count_kv")
    if isinstance(heads, list):
        if len(heads) < layers or any(type(h) is not int or h != heads[0] for h in heads):
            return result
        heads = heads[0]
    fmt = "fp16" if kv == "auto" else kv
    if type(heads) is not int or heads <= 0 or fmt not in ("fp16", "q8_0"):
        return result
    if fmt == "q8_0":
        slots = 1  # Inkling2::one_sequence
    row = 2 * heads * (2 * dim if fmt == "fp16" else dim + 2 * (dim // 32))
    rings = sum(sliding)
    full = len(sliding) - rings
    fixed_rows = rings * min(context, window + prompt_batch)
    initial = min(context, 4096) if memory == "balanced" else context
    result.update(kv_initial_bytes=(fixed_rows + full * initial) * row * slots,
                  kv_max_bytes=(fixed_rows + full * context) * row * slots,
                  kv_format=fmt, attention_layers=len(sliding), sliding_layers=rings,
                  sequence_count=slots, draft_enabled=False, reason=None)
    taps, embd = number("shortconv.l_cache"), number("embedding_length")
    if taps and 2 <= taps <= 8 and embd:
        result["recurrent_bytes"] = len(sliding) * (taps - 1) * (2 * heads * dim + 2 * embd) * 4 * slots
    return result


def estimate(headers, context, *, kv="fp16", memory="legacy", parallel=1, batch=None, draft=True, prompt_batch=1024):
    result = {"kv_initial_bytes": None, "kv_max_bytes": None, "recurrent_bytes": None,
              "working_bytes": None, "reason": "architecture geometry not estimated"}
    if not headers:
        result["reason"] = "GGUF geometry unavailable"
        return result
    meta = headers[0].metadata
    arch = meta.get("general.architecture")
    result["architecture"] = arch
    if arch not in ("qwen35moe", "qwen4exp", "inkling2_loop", "inkling2"):
        return result
    if not isinstance(parallel, int) or isinstance(parallel, bool) or parallel < 1 or (
            batch is not None and (not isinstance(batch, int) or isinstance(batch, bool) or batch < 0)):
        result["reason"] = "parallel slot count is not a valid integer"
        return result
    # The engine has one base sequence plus N batch slots when parallel > 1.
    slots = 1 + (batch if batch is not None else parallel if parallel > 1 else 0)
    if arch in ("inkling2_loop", "inkling2"):
        return _estimate_inkling(result, meta, context, kv, memory, slots, prompt_batch)
    names = {t.name for header in headers for t in header.tensors}
    def number(key, default=None):
        n = meta.get(arch + "." + key, default)
        return n if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else None
    count, nextn = number("block_count"), number("nextn_predict_layers", 0)
    heads, dim = number("attention.head_count_kv"), number("attention.key_length")
    qwen4 = arch == "qwen4exp"
    label = "Qwen4" if qwen4 else "Qwen35MoE"
    if not count or nextn is None or nextn >= count or not heads or not dim or number("attention.value_length") != dim:
        result["reason"] = f"{label} KV geometry incomplete"
        return result
    if kv == "auto":
        kv = "q8_0" if not qwen4 and dim % 32 == 0 else "fp16"
    result["kv_format"] = kv
    base = count - nextn
    draft_name = f"blk.{base}.nextn.eh_proj.weight"
    enabled = draft and draft_name in names and not any(
        f"blk.{base}.{key}" in names for key in ("nextn.embed_tokens.weight", "nextn.shared_head_head.weight"))
    layers = range(base + int(enabled))
    attn = [i for i in layers if f"blk.{i}.attn_k.weight" in names]
    gdn = [i for i in layers if f"blk.{i}.attn_qkv.weight" in names
           or (qwen4 and f"blk.{i}.attn_qkv_gate.weight" in names)]
    if qwen4:
        # Match Qwen4::load_geometry before using the fixed index and history dimensions.
        if (base != 40 or nextn != 1 or heads != 2 or dim != 256 or number("embedding_length") != 2048
                or number("attention.indexer.head_count") != 4 or number("attention.indexer.key_length") != 128
                or "per_layer_token_embd.weight" not in names or (draft and not enabled)
                or attn != list(range(3, 40, 4)) + ([40] if enabled else [])
                or gdn != [i for i in range(40) if i % 4 != 3]):
            result["reason"] = "Qwen4 layer, draft or index geometry incomplete"
            return result
    if len(attn) + len(gdn) != len(layers) or kv not in ("fp16", "q8_0") or (kv == "q8_0" and dim % 32):
        result["reason"] = f"{label} layer or KV geometry incomplete"
        return result
    row = 2 * heads * (dim * 2 if kv == "fp16" else dim + (dim // 32) * 2)
    initial = min(context, 4096) if memory == "balanced" else context
    result.update(kv_initial_bytes=len(attn) * row * initial * slots,
                  kv_max_bytes=len(attn) * row * context * slots,
                  attention_layers=len(attn), sequence_count=slots, draft_enabled=enabled, reason=None)
    if qwen4:
        # Qwen4::card_row_bytes includes 256 floats per attention layer in addition to K and V.
        index_row = len(attn) * 256 * 4 * slots
        result.update(index_initial_bytes=index_row * initial, index_max_bytes=index_row * context)
    state, groups, rank, inner = (number(k) for k in ("ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.inner_size"))
    if not gdn:
        result["recurrent_bytes"] = 0
    elif all(v is not None and v > 0 for v in (state, groups, rank, inner)):
        result["recurrent_bytes"] = len(gdn) * (3 * (2 * groups * state + inner) + rank * state * state) * 4 * slots
        if qwen4:
            # Qwen4::recurrent_floats also keeps nine PLE convolution rows and two token IDs.
            result["recurrent_bytes"] += (9 * 4 * 2048 + 2) * 4 * slots
    return result


def report(result, say):
    def size(value):
        return "unknown" if value is None else f"{value / (1 << 30):.3f} GiB"
    say(f"  KV allocation estimate: initially {size(result['kv_initial_bytes'])}; "
        f"at maximum context {size(result['kv_max_bytes'])}")
    if "index_max_bytes" in result:
        say(f"  additional QSA index: initially {size(result['index_initial_bytes'])}, "
            f"at maximum context {size(result['index_max_bytes'])}")
    if result.get("kv_format"):
        say(f"  effective KV format: {result['kv_format']}")
    if "sliding_layers" in result:
        say(f"  {result['sequence_count']} sequence buffer(s), {result['sliding_layers']} sliding-window "
            f"visits out of {result['attention_layers']}. Separate drafter caches excluded.")
    elif result.get("sequence_count"):
        say(f"  includes {result['sequence_count']} sequence buffer(s) and "
            f"{'an enabled' if result['draft_enabled'] else 'no'} draft block")
    say(f"  recurrent sequence state: {size(result['recurrent_bytes'])}; "
        "additional working memory (scratch, speculative snapshots, caches): unknown")
    if result.get("reason"):
        say("  " + result["reason"])
    say("  These components are not a total memory requirement; weights, expert copies, "
        "the server and macOS also need memory.")
