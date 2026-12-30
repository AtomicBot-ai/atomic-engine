"""The CUDA DS41 R2 launcher's single-sequence text protocol."""
from __future__ import annotations

from serve.frontend import Event, OutputParser
from serve.server_parts.engines import EngineDied
from strata_control import retired

BOS, EOS = 0, 1
ASSISTANT, THINK, END_THINK = 128804, 128821, 128822
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


class InvalidReady(EngineDied):
    """Retrying the same command cannot fix a worker protocol mismatch."""


def requested_context(cfg):
    return retired.ds41_context(cfg["args"], shared=cfg.get("engine_platform") == retired.DS41_POLY)


def ready_context(fields, expected, batch_slots):
    context = retired.ds41_context_value(fields[1]) if len(fields) >= 2 else None
    if (fields[0] != "READY" or context is None or (expected is not None and context != expected)
            or "stop" not in fields[2:] or batch_slots):
        size = expected if expected is not None else f"{retired.DS41_MIN_CONTEXT}..{retired.DS41_MAX_CONTEXT}"
        raise InvalidReady(f"ds41-r2 expected READY {size} stop without batch slots, "
                           f"got {' '.join(fields)[:120]} (batch_slots={batch_slots})")
    return context


def check_binding(host, key):
    if host not in ("127.0.0.1", "localhost", "::1") and not key:
        raise ValueError("ds41-r2 requires --api-key outside localhost")


def check_settings(cfg):
    if cfg.get("parallel", 1) != 1 or cfg.get("replicas") or cfg.get("split_serve"):
        raise ValueError("ds41-r2 runs one request at a time on one GPU")
    if cfg.get("window", 6) != 6:
        raise ValueError("ds41-r2 requires window 6")
    if "max_context" in cfg and (type(cfg["max_context"]) is not int or cfg["max_context"] != requested_context(cfg)):
        raise ValueError("ds41-r2 max_context must match the launch command. Use setup --family ds41-r2 --context N")
    for key in ("vision", "images", "max_active_decode", "decode_quantum", "warm_start",
                "pin_dir", "cache_dir", "pin_cache_mib", "shared_prefix_mib", "shared_prefix_dir",
                "radix_prefix", "prefill_cache_bias", "prefill_cache_bias_max", "prefill_prefetch",
                "trace_events", "reasoning_loop_recovery", "reasoning_close_retry", "answer_room",
                "truncate_middle", "drafting", "batch_telemetry", "user_args", "mcp_servers"):
        if cfg.get(key):
            raise ValueError(f"{key} is not supported by ds41-r2")
    if any(k.startswith("conversation_cache_") and v for k, v in cfg.items()):
        raise ValueError("ds41-r2 does not support conversation cache settings")
    if cfg.get("mtp") is not None or cfg.get("effort_position") == "end":
        raise ValueError("ds41-r2 uses DSpark and the official template's effort position")
    check_request({key: value for key, value in cfg.items() if key != "ds41_quant"})
    sampling = cfg.get("sampling")
    if sampling is not None:
        if not isinstance(sampling, dict):
            raise ValueError("ds41-r2 sampling must be an object")
        check_request(sampling)


def check_request(req):
    if any(key in req for key in ("ds41_quant", "quant", "quantization")):
        raise ValueError("ds41-r2 quantization is selected at setup with --ds41-quant")
    # parse_gen accepts more keys than the DSpark verifier. It requires on-device
    # greedy picks, with no host logits, penalties, grammar or token filtering.
    for key, default in (("temperature", 0), ("top_p", 1), ("min_p", 0),
                         ("presence_penalty", 0), ("frequency_penalty", 0),
                         ("repetition_penalty", 1), ("repeat_penalty", 1), ("n", 1), ("best_of", 1)):
        if req.get(key) not in (None, default):
            raise ValueError(f"ds41-r2 requires {key}={default} (single greedy completion)")
    if req.get("top_k") not in (None, 0, 1):
        raise ValueError("ds41-r2 requires greedy decoding (top_k 0 or 1)")
    # Legacy logprobs=0 still requests each sampled token's probability.
    if req.get("logprobs") is not None and req["logprobs"] is not False:
        raise ValueError("logprobs is not supported by ds41-r2")
    for key in ("logit_bias", "allowed_token_ids", "strata_mcp", "do_sample", "ignore_eos",
                "reasoning_budget_tokens", "reasoning_budget", "thinking_token_budget",
                "thinking_budget", "thinking_budget_tokens", "thinking_max_codeblocks"):
        if req.get(key):
            raise ValueError(f"{key} is not supported by ds41-r2")
    for key in ("top_logprobs", "strata_pin", "strata_prefix", "strata_checkpoint", "strata_tune",
                "cvec", "experimental_speed_projection", "penalty_last_n", "repeat_last_n",
                "grammar", "guided_json", "guided_regex", "guided_choice", "structured_outputs",
                "typical_p", "mirostat", "stop_token_ids", "min_tokens", "min_new_tokens"):
        if req.get(key) is not None:
            raise ValueError(f"{key} is not supported by ds41-r2")
    if req.get("script_filter") not in (None, "off"):
        raise ValueError("ds41-r2 does not support script_filter")
    for block, name in (("text", "format"), ("output_config", "format"), ("thinking", "budget_tokens")):
        if isinstance(req.get(block), dict) and req[block].get(name) is not None:
            if name == "format" and req[block][name] == {"type": "text"}:
                continue
            raise ValueError(f"{block}.{name} is not supported by ds41-r2")
    if req.get("response_format") not in (None, {"type": "text"}) or req.get("output_format"):
        raise ValueError("ds41-r2 supports plain text and automatic tool calls only")
    choice = req.get("tool_choice")
    if isinstance(choice, dict):
        choice = choice.get("type")
    if choice not in (None, "auto") and not (choice == "none" and not req.get("tools")):
        raise ValueError("ds41-r2 supports only automatic tool_choice with tools")


def thinking(ids):
    if (len(ids) < 3 or ids[0] != BOS or ids[-2] != ASSISTANT or ids[-1] not in (THINK, END_THINK)):
        raise ValueError("ds41-r2 needs a complete chat prompt ending with an assistant generation marker")
    return ids[-1] == THINK


class Parser(OutputParser):
    """Only a real 1214 control token can end reasoning, even on a truncated stream."""

    def feed_token(self, token, piece):
        if token == THINK:
            self.state = "reasoning"
            return []
        if token == END_THINK:
            return self.feed(self.think_end) if self.state == "reasoning" else []
        if self.state == "reasoning":
            return [Event("reasoning", piece)] if piece else []
        return self.feed(piece)  # standard DSML parsing after the reasoning
