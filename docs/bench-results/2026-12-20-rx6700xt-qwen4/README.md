# Qwen4 on a Windows RX 6700 XT with HIP

Community measurement, 2026-12-20. One RX 6700 XT completed all three 256-token
requests at a median **50.24 tokens/s** with `strata-poly` and **20.53 tokens/s**
with llama.cpp. This compares two specific builds on short prompts. It does not
measure the effect of IQ4_NL against a previous Atomic Engine build.

## System and binaries

- Windows 11 Pro x64 build 26300, Radeon RX 6700 XT (gfx1031, 12,272 MiB),
  driver 32.0.21045.35002, Xeon E5-1680 v3 (8 cores, 16 threads), 64 GiB RAM, NVMe.
  PCIe link, clocks, power and background activity were not recorded during the runs.
- Atomic Engine built locally from `8d1ae9dc8` with the changes recorded in
  `19062d309`. The measured `strata-poly.exe` SHA-256 was
  `a947a23fafea3c1a15dda3f6d0009ca55a83617073fed04ace569b914f23277b`.
  See [Windows build and checks](../../models/qwen4.md#windows-rx-6700-xt).
  ROCm 10.2.0, MSVC 14.44 headers and Windows SDK 10.0.26100.0.
  The engine automatically loaded `terminal/data/profiles/qwen4exp-40x256.prof`.
- llama.cpp Windows ROCm 10.0 build b13494, commit `22089e2be`, from Atomic Chat.
- Both engines read the same single GGUF from
  `mradermacher/Swift-Qwen4-35B-A3B-LiberShift-i1-GGUF`, IQ4_XS, stored as
  `model.gguf`, 31,497,151,712 bytes. SHA-256
  `3157850a482d3378df9895b228022df9c3015f991a40ceb8375798296a020502`.
  Original revision unavailable. Text only, no draft model, thinking off.

## Decode results

| Series | Engine | CPU workers | Stars | Languages | Novel | Median (tokens/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fixed256 | strata-poly | 8 | 50.24 | 49.40 | 50.30 | 50.24 |
| fixed256 | llama.cpp | 8 | 20.26 | 20.53 | 20.56 | 20.53 |
| auto128 | strata-poly | 11 | 42.44 | 44.89 | 48.55 | 44.89 |
| auto128 | llama.cpp | 8 | 20.36 | 20.59 | 20.82 | 20.59 |

[Per-request timings](runs.csv) include warmups. For each stream the client measured
`(generated_tokens - 1) / first_to_last_s` with Python's monotonic performance
counter, excluding loading, prompt processing and the first token. The engines'
reported decode times agreed within 0.3 ms per measured request. Each request
reached its cap. Outputs were generated independently and can differ.

In fixed256 the Windows GPU process counter `DedicatedUsage` after warmup and
after the final request read 10,332.7 and 10,426.2 MiB for Atomic Engine, and
11,280.6 MiB both times for llama.cpp. These samples do not measure peak usage.
Atomic Engine keeps a packed IQ4_NL cache plus expanded codes for attention.
Both engines used system memory and the GPU. Selected startup output follows.

```text
strata-poly: Qwen4 iq4_nl KV cache: 576 bytes a row (288 K + 288 V)
strata-poly: loaded in 11.4 s; 4395 of 10240 routed experts in VRAM (6.8 GiB), 8 CPU threads
READY 16384 stop

common_params_fit_impl:   - ROCm0 (AMD Radeon RX 6700 XT): 41 layers (20 overflowing),  10978 MiB used,   1139 MiB free
llama_kv_cache: size =   90.00 MiB ( 16384 cells,  10 layers,  1/1 seqs), K (iq4_nl):   45.00 MiB, V (iq4_nl):   45.00 MiB
resolve_fused_ops: Flash Attention over K/V rows not supported, set to disabled
```

## Replay

Use a fresh process for each engine and series. Set `HIP_VISIBLE_DEVICES=0`.
Set `$env:GGUF` to the same file and use an available loopback port for `$port`.
For fixed256 the commands, with executable paths abbreviated, were

```powershell
strata-poly.exe --serve --model $env:GGUF --max-context 16384 --threads 8 --no-draft --kv iq4_nl
llama-server.exe --model $env:GGUF --ctx-size 16384 -np 1 -t 8 -kvu -ctk iq4_nl -ctv iq4_nl -fa auto --fit on --fit-target 1024 --device ROCm0 --host 127.0.0.1 --port $port --no-webui --offline -lv 4
```

Run the engines one at a time. Use [the exact token IDs](prompts.json) in file
order, including the Qwen4 chat template. The four Russian prompts ask for
nature facts, a description of star formation, language study tips and a science
fiction chapter. Keep the process alive for the four requests. Wait for each to finish.

1. Run auto128 first, llama.cpp then Atomic Engine. Omit `-t 8` and `--threads 8`.
   Generate 32 warmup tokens and then 128 tokens per measured request.
2. Run fixed256 next, Atomic Engine then llama.cpp. Use the commands above.
   Generate 128 warmup tokens and then 256 tokens per measured request.
3. For Atomic Engine, after `READY` write one line per request to stdin,
   `GEN N temperature=0 top_k=1 seed=42 IDS`, replacing N with the cap and
   IDS with the comma-separated token IDs. Time the `T` frames and check
   each `DONE` count. Send `QUIT` at the end.
4. For llama.cpp, POST to `/completion` with the ID array as `prompt`, the cap
   as `n_predict`, `stream=true`, `return_tokens=true`, `cache_prompt=false`,
   `temperature=0`, `top_k=1`, `seed=42` and `repeat_penalty=1`.
   Time the streamed tokens and check the final `timings.predicted_n`.

The two series differ in warmup, output length, order and CPU worker settings.
They cannot isolate a threading effect. Each prompt was 50–62 tokens after
warmup. Full 16K occupancy, output quality, other cards and other models remain
untested. This is a custom comparison outside the draft standard protocol.

During preparation the first HIP startup failed with `seq_buf: not in a buffer
of the sequence`. The fix skips segmented batch initialization for IQ4_NL.
The first llama.cpp launch at default verbosity lacked the cache details
required by the harness. It was stopped before generation and repeated with
`-lv 4`. Neither startup yielded a timed response.
