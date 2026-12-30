# LoRA adapters in `strata-poly` (Qwen4)

Status: opt-in, CUDA build only tested. Without `--lora`, the engine is unchanged.

## What it does

`strata-poly` can load llama.cpp-format LoRA adapter GGUFs and add their deltas while it runs the
model. PolyStrata already had this; this change brings the same option to atomic-engine.

```text
strata-poly ... --lora /path/adapter.gguf          # scale 1.0
strata-poly ... --lora /path/adapter.gguf:0.5      # scale 0.5
strata-poly ... --lora a.gguf --lora b.gguf        # stacked
```

A second and third `--lora` are added over the first one. The option is off by default: the engine
runs the same kernels on the same weights when `--lora` is absent.

## Targets

The dense matrices `ssm_out`, `attn_output`, `ffn_down_shexp`, `attn_q` (and `attn_qkv_gate`), `attn_k`,
`attn_v`, `ssm_beta_alpha`, `ffn_gate_shexp` and `ffn_up_shexp`, plus routed-expert `ffn_down_exps`.

The fused views need one extra step. atomic-engine's GGUF reader exposes `attn_qkv_gate` as two views
(`attn_qkv` + `attn_gate`) and `ssm_beta_alpha` as (`ssm_alpha` + `ssm_beta`). An adapter names the
fused matrix as the GGUF stores it, so with `--lora` the engine asks the reader for
`Qwen4Fused::gdn`. Without `--lora` the reader keeps the split views, as before.

## Where the code is

- `engine/src/poly/lora.hpp`: reads the adapter GGUFs and maps their tensors to model matrices.
- `engine/src/poly/kernels.cu`: `lora_add*` kernels for the dense deltas (plain and Q8_1 input) and
  `lora_exps_*` kernels for the routed-expert deltas.
- `engine/src/poly/cpu_experts.cpp`: the same routed-expert deltas when the expert runs on the CPU.
- `engine/src/poly/engine.cpp`, `engine.hpp`, `qwen4.cpp`, `qwen4.hpp`, `main.cpp`: the option, the
  fused-view request, and the attach calls per layer.

## Measured

Machine: RTX 4060 Laptop, 8 GB VRAM, 30 GB RAM, i7-13700HX, Linux. Model:
Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS, `--max-context 131072`, `--kv q8_0`.
Adapters: two llama.cpp GGUFs (Cyber, LangLock-rl).

Load with both adapters:

```text
LoRA: 216 dense target matrices on 34 layers, 28 routed-expert pairs
LoRA: routed-expert ffn_down_exps on 28 layers
loaded in 12.5 s
```

VRAM at rest, same config: 7098 MiB without `--lora`, about 7493 MiB with it.

Prompt of 120,652 tokens, 256 generated tokens:

| Build | prefill tok/s | TTFT | decode tok/s |
|---|---|---|---|
| without `--lora` (3 runs, median) | 1915 | 63.0 s | 71.5 |
| with both adapters (1 run) | 1462 | 82.5 s | 49.8 |

Prompt of 60,232 tokens, context 65536, both adapters, 3 runs: prefill 1618 tok/s, TTFT 37.2 s,
decode 75.3 tok/s (68.0 / 75.3 / 79.2). The short-prompt cost of the adapters is inside the run-to-run
spread: 260 generated tokens, 3 runs, 88.0 / 140.1 / 148.8 tok/s with adapters against
59.7 / 131.3 / 142.9 without.

## Limits

- Builds tested: CUDA only. HIP and SYCL were not built, and Metal was not built.
- Long context costs decode speed with adapters. The measurement with adapters at 121k is a single
  run. The MTP draft head is not adapted, and its acceptance fell from 136/200 to 119/245 at 121k;
  at 60k it was 170/270. Whether the fall is the cause of the slower decode is not established.
- Adapter GGUFs must use the llama.cpp tensor names and layout. Other formats are rejected.
- VRAM is tight on an 8 GB card: about 7500 MiB with adapters and a 131072-token context.
