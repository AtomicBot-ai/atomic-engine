# Deterministic MoE mode on RTX 4070 Laptop

On Qwen4-35B-A3B AD-IQ2_XS, `--deterministic` reproduced all five 64-token
outputs across two starts. For fresh prompts, it took 29% longer to finish
than the default mode and 8% longer than ordinary decoding without drafts.

| Mode | Expert slots at load | Prefill, tok/s | Generation, tok/s | First token, ms | Completion, ms | Matches across starts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default with MTP | 4354 | 1387.54 | 97.29 | 743 | 1420 | 1/5 |
| Plain, no drafts or lookup | 4699 | 1364.42 | 67.30 | 757 | 1696 | 0/5 |
| Deterministic | 4182 | 1232.99 | 63.48 | 834 | 1832 | 5/5 |

Compared with the default, deterministic prefill was 11.1% slower and
generation was 34.8% slower. With drafting already disabled, the corresponding
gaps were 9.6% and 5.7%. MTP acceptance varied by prompt and run. In addition
to changing speculation, these settings left different amounts of room for
experts. Deterministic mode reserves the entire KV cache at load and holds
expert placement fixed. See the [earlier routing traces](../2026-12-30-qwen4-repeat/).

**Immediate repeats.** The first two modes reused 1023 of 1024 prompt tokens.
Their median first-token times were 25 ms and 24 ms, but neither reproduced
the previous full answer in either trial. Deterministic mode read the entire
prompt again, took 826 ms to the first token, and matched both times.

**Limits.** The five comparisons include the warmup and the repeated prompt.
Only three distinct prompts contributed to the speed medians. Both deterministic
launches had the same number of expert slots and used the same profile. The
result does not establish repeatability across different placements. The Metal
protocol test on an M4 Max with 48 GB used a synthetic LFM2 MoE fixture.
It checked identical output after immediate repetition and after another
request, full prompt reads, no drafts, and rejection of nonzero temperature.
No speed claim is made for Metal or other models.

## How to read the numbers

Windows 11 Pro, GeForce RTX 4070 Laptop 8 GiB, Core i7-14700HX, 64 GB RAM.
The worker used Qwen4-35B-A3B-AD-IQ2_XS.gguf, the bundled
`qwen4exp-40x256.prof`, a 4096-token context and memory-mapped PLE.
All modes use the same CUDA 13.1 Release binary for SM89, built from the
working tree based on b563bd21f with the memory changes and the new flag.
The automatic memory controller was off. No diagnostic logit patch was used.

Each mode ran twice in a fresh process. The order was default, plain,
deterministic, then the reverse. Each launch ran one warmup, three distinct
1024-token prompts and an immediate repeat of the last prompt. Every request
asked for 64 tokens at temperature zero, with an out-of-vocabulary stop ID.
The table uses medians of the six fresh requests per mode. The immediate
repeat is separate. Output comparisons use every generated ID. The prompts
come from [the memory speed study](../2026-12-29-memory-speed/measure.py).

Prefill is tokens read divided by the worker's prompt time. Generation is
63 intervals divided by wall time between receiving tokens 1 and 64.
First-token and completion times start when sending the request and end
when receiving the first token and `DONE` respectively. Worker startup
is excluded. Each mode can produce different text and route different
experts. This measures the cost of the full setting for this workload.
It cannot isolate an individual kernel or establish a general slowdown.

## Reproduce

Build the native CUDA `strata-poly` target. Use a fresh directory with
`build/strata-poly.exe` and copy `terminal/data/profiles/qwen4exp-40x256.prof`
beside the executable. Put the CUDA runtime on PATH and set `QWEN_GGUF`
to the model path. Copy [bench.py](bench.py), [summary.py](summary.py) and
the previous study's [measure.py](../2026-12-29-memory-speed/measure.py)
into the fresh directory. With Python 3.12, run

```powershell
python bench.py
python summary.py .
```

Run `python summary.py runs` in this report directory to inspect the
[saved measurements](runs/) without a GPU.
