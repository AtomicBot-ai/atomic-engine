# DeepSeek V4.1 Flash 1214 with limited RAM

On an RTX 5090 and a Ryzen 9 9950X3D, reading likely CPU experts before
startup finished and requesting missing pages during generation raised
throughput from 33.57 to 62.92 tokens/s. This combination also read ahead
while loading the GPU cache. It added 5.09 seconds to startup. The two
measured requests together took 5.63 seconds instead of 10.06 seconds.

## RTX 5090, 32 GiB VRAM, 119.72 GiB container RAM limit

Ubuntu 24.04.2, CUDA 13.0, driver 595.104.02, SM120, no container swap.
Each row uses a new process. Read volume counts the two measured requests.

| Mode | Startup (s) | Generation (tok/s) | Mean time to first token (ms) | Read (GiB) | Startup + all three requests (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 10.10 | 33.57 | 1,248 | 22.95 | 30.32 |
| Partial preload | 18.93 | 55.47 | 851 | 5.44 | 30.82 |
| Read ahead during verification | 9.76 | 44.11 | 1,304 | 22.06 | 26.34 |
| All three settings | 15.19 | 62.92 | 799 | 5.28 | 25.58 |
| Strata | 24.57 | 22.09 | 1,866 | 15.06 | 48.16 |

The combined run placed 2,304 experts in the GPU cache and read another
6,502 CPU experts before accepting requests. Peak process RSS rose from
65.49 to 80.09 GiB. Linux recorded 35,312 major page faults during the
two requests, down from 166,735. All three atomic-engine variants matched
the baseline token for token, including the warmup.

## RTX 5090, 32 GiB VRAM, 120.67 GiB container RAM limit

This second machine used a Ryzen 9 5950X, Ubuntu 24.04.2, CUDA 13.0
and driver 595.91.07. It had a different CPU and storage from the
9950X3D machine. Compare rows within this table.

| Mode | Startup (s) | Generation (tok/s) | Two requests (s) | Read (GiB) | Startup + all three requests (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Auto before Compact | 45.27 | 30.89 | 12.09 | 5.68 | 68.85 |
| Auto with Compact set manually | 45.33 | 31.73 | 11.74 | 5.67 | 68.59 |
| Strata | 79.82 | 12.47 | 25.94 | 0.06 | 120.16 |
| llama.cpp b13813 | 19.26 | 6.74 | 50.38 | 26.86 | 130.77 |

Compact raised the number of GPU experts from 2,304 to 2,560. All 384
output tokens matched the local Auto control. Strata and llama.cpp produced
different answers. Read volume covers the two measured requests. Including
startup and warmup, the four processes read about 98.32, 98.23, 137.38 and
113.94 GiB respectively.
For this host, `matched_baseline` refers to Auto before Compact.

The [llama.cpp b13813 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13813)
used CUDA 13.5, greedy DSpark with up to five draft tokens, lazy memory
mapping and `--n-cpu-moe 36`. The first request took 61.13 seconds after
the server became ready. The next two accepted 186 of 335 draft tokens.
All three local HTTP requests used the same input token IDs as Auto and
reused zero tokens. The server exited successfully with a warning that
the CUDA compute buffer was 2,370.7 MiB instead of the expected 2,323.3 MiB.

## RTX 4090 with 48 GiB VRAM, EPYC 7662

The card reported 49,140 MiB of VRAM. Results can differ on a standard
24 GiB card. The host was an Ubuntu 22.04 VM running an Ubuntu 24.04
container with CUDA 13.0, driver 580.95.05 and SM89. Each row used a
cgroup v2 RAM limit with swap disabled.

| RAM (GiB) | Mode | Startup (s) | Generation (tok/s) | Two requests (s) | Read (GiB) | Startup + all three requests (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | Baseline | 34.02 | 9.83 | 33.47 | 33.94 | 91.47 |
| 32 | Both read-ahead settings | 16.77 | 14.45 | 24.58 | 30.63 | 57.66 |
| 32 | Auto with parallel reclaim | 32.12 | 20.27 | 17.94 | 19.69 | 63.35 |
| 64 | Baseline | 50.97 | 18.24 | 19.13 | 17.11 | 86.63 |
| 64 | All three settings | 21.12 | 26.37 | 14.05 | 16.02 | 46.69 |
| 64 | Auto with serial reclaim | 39.01 | 33.54 | 11.21 | 9.47 | 59.01 |
| 64 | Auto with parallel reclaim | 39.08 | 34.64 | 10.46 | 9.47 | 58.22 |
| 64 | Parallel reclaim with Compact set manually | 41.84 | 37.98 | 9.57 | 8.06 | 59.61 |
| 64 | Auto B40 with Compact selected automatically | 42.20 | 38.10 | 9.55 | 8.06 | 60.14 |
| 64 | Deferred CPU preload experiment | 29.54 | 27.68 | 13.13 | 19.00 | 54.89 |
| 64 | Overlap GPU loading and reclaim | 40.03 | 34.90 | 10.46 | 9.43 | 59.26 |
| 64 | Route prediction experiment | 39.26 | 33.43 | 10.78 | 9.47 | 59.01 |
| 64 | Temporary GPU slot experiment | 40.14 | 33.84 | 10.67 | 9.43 | 59.69 |
| 64 | Strata | 23.02 | 15.90 | 20.57 | 43.24 | 59.44 |
| 64 | llama.cpp b13813 | 30.94 | 0.89 | 311.60 | 29.02 | 613.97 |
| 128 | Baseline | 48.63 | 23.07 | 14.29 | 16.44 | 79.46 |
| 128 | All three settings | 31.47 | 48.83 | 7.75 | 5.17 | 46.87 |

At 32 GiB the first two runs filled 2,493 of the planned 3,904 GPU entries.
Auto retried after reclaiming pages, filled all 3,904 and read 1,292
more experts into RAM.
At 64 and 128 GiB it filled all 3,904. With the three settings enabled,
the remaining RAM budget allowed 271 CPU experts at 64 GiB and all
4,902 candidates at 128 GiB. Each atomic-engine variant matched its
own RAM limit's baseline on all 384 output tokens. The two-request time
includes the first token and excludes warmup. Read volume covers the
same two requests only.

The Auto builds added a fourth step. After uploading GPU weights, the
loader asked Linux to discard their clean source pages and measured RAM
again. At 64 GiB, both builds credited 30.96 GiB and read 4,052 CPU experts.
The worker selected B40 without any manual read-ahead or reclaim flags.
Parallel reclaim took 8.02 seconds compared with 7.56 seconds for serial
reclaim. The difference in generation rate between these two single runs
does not establish a benefit from parallelism. For short sessions the
three-setting variant finished sooner. Set `STRATA_POLY_DS41_RECLAIM_SEED=0`
to skip this step.

With `STRATA_POLY_DS41_COMPACT=1`, the GPU held 4,384 experts instead of
3,904. The loader packed 2,592 entries, kept the 32 base slots and left
1,760 full-size slots for replacements. Compared with parallel reclaim
alone, generation was 9.65% faster in this run. The two requests saved
0.90 seconds but startup added 2.76 seconds. All 384 output token IDs
matched. Strata used six experts and produced different answers.

After adding Compact to Auto B40, a launch with no worker environment
overrides logged `DS41_COMPACT active=1` with the same 4,384 GPU entries.
It matched all 384 output IDs. Compared with Auto before Compact,
generation rose from 34.64 to 38.10 tokens/s. Startup took 3.12 seconds
longer, so the session with three short requests took 1.92 seconds longer.
The two Compact rows check whether Auto selects the same path. The small
difference between them does not establish a speed advantage for either.

On this card, llama.cpp used the same release and draft settings as on the
5950X host, with `--n-cpu-moe 32`. It reached the 64 GiB cgroup limit
without an OOM kill. During the two measured requests it recorded 224,984
major page faults and accepted 189 of 320 draft tokens. The client and
server both measured 0.893 tokens/s. Inputs matched, with no prefix reuse.
All three outputs differed from Auto. The loader warned about using CPU
tensor overrides with memory mapping. This run covers only that placement
and loading mode. The server exited successfully with the same CUDA buffer
size warning as on the 5950X host.

The separate `IDLE_PREFAULT` prototype read 16 CPU experts before
`READY` and five between verification windows before reaching its RAM
reserve. With no pauses between requests, time from launch to the first
token fell from 40.72 to 32.05 seconds. The two later requests read
twice as much from disk and generation slowed by 20%. This prototype
stayed outside the default worker.

The `PIPELINE_SEED` experiment reclaimed completed blocks during GPU
loading. It kept 4,051 CPU experts warm and matched all 384 output IDs.
GPU loading took 18.19 seconds instead of 9.92. This consumed the time
saved on reclaim, so the experiment stayed outside the default worker.

The separate `ROUTE_AHEAD` prototype used the previous 64 accepted
windows to predict experts two layers ahead. Of 5,174 first choices,
850 matched. Only 24 predictions triggered hints for cold weights and
none of those matched. Disk reads stayed near 9.47 GiB. All 384 tokens
matched the baseline. The predictor stayed outside the default worker.

The `MISS_STAGE` prototype copied 267 groups of weights already in RAM
to one temporary GPU slot during the two measured requests. Host work
fell by 65 ms. Preparing the groups took 89 ms and GPU wait time rose
by 37 ms. The timers can overlap. All 384 tokens matched, but generation
slowed by 2.30% in this run. The prototype stayed outside the default worker.

## PR #38 on the same IQ2_XXS weights

We compared [PR #38](https://github.com/AtomicBot-ai/atomic-engine/pull/38)
at `9a36e035` with the same revision plus our RAM loading changes.
Both ran in Auto with no manual optimization flags. The controls reuse
the earlier Compact runs on the same two hosts. The EPYC 7662 used Auto
Compact and the Ryzen 9 5950X used manually enabled Compact.

| GPU / RAM limit (GiB) | atomic-engine build | Startup (s) | Generation (tok/s) | Two requests (s) | Read (GiB) | Startup + all three requests (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4090 48 / 64 | Earlier Compact | 42.20 | 38.10 | 9.55 | 8.06 | 60.14 |
| 4090 48 / 64 | PR only | 58.72 | 19.24 | 17.44 | 15.36 | 92.56 |
| 4090 48 / 64 | PR + RAM changes | 43.02 | 37.37 | 9.69 | 8.06 | 61.16 |
| 5090 32 / 120.675 | Earlier Compact | 45.33 | 31.73 | 11.74 | 5.67 | 68.59 |
| 5090 32 / 120.675 | PR only | 28.39 | 15.71 | 22.70 | 21.54 | 74.80 |
| 5090 32 / 120.675 | PR + RAM changes | 46.98 | 31.41 | 11.90 | 5.66 | 70.60 |

All three builds used Compact and dynamic replacement during verification.
They held 4,384 experts on the 4090 and 2,560 on the 5090. The combined
build read ahead and preloaded 4,037 and 6,246 CPU experts respectively.
It also reclaimed GPU source pages on the 4090. During the two measured
requests, major page faults fell from 181,056 to 47,580 on the 4090 and
from 167,830 to 53,278 on the 5090 compared with the PR alone. On the
5090 the PR alone reached readiness sooner but took longer overall.

Both new builds matched all 111 input IDs and 384 output IDs from their
local control. The combined build trailed the earlier Compact run by
1.9% and 1.0% respectively. One run per build cannot establish a regression.
The IQ2_XXS pack did not activate the PR's Q2_K CPU fast path. Other
quantizations were not measured. On the 4090 the PR-only cgroup swap
limit changed from zero to unlimited, but the host had no swap and
observed swap use stayed at zero. Its RAM limit stayed at 64 GiB.

## Consumer GPUs with 64 GiB available

Both hosts used Linux, CUDA 13, driver 580.95.05 and no swap. The 24 GiB
RTX 4090 ran on a Ryzen 9 5950X with a 64 GiB cgroup limit. The 32 GiB
RTX 5090 ran on an EPYC 7B13 with a fixed 170.825 GiB limit. A separate
process kept 106.825 GiB resident to leave 64 GiB on that host. The CSV
records the actual cgroup limit. Compare engines within each host.

| GPU | Build | Startup (s) | Generation (tok/s) | Two requests (s) | Read (GiB) | Startup + all three requests (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4090 24 GiB | atomic-engine PR #38 + RAM changes | 20.58 | 20.30 | 16.46 | 15.14 | 48.20 |
| 4090 24 GiB | Strata | 15.80 | 11.54 | 29.43 | 71.87 | 66.99 |
| 4090 24 GiB | llama.cpp b13813 | 12.41 | 5.14 | 84.96 | 54.71 | 149.70 |
| 5090 32 GiB | atomic-engine Auto before Compact | 23.29 | 1.58 | 167.49 | 44.18 | 222.59 |
| 5090 32 GiB | atomic-engine PR #38 + RAM changes | 199.81 | 5.65 | 54.01 | 55.36 | 291.91 |
| 5090 32 GiB | Strata | 24.18 | 11.87 | 27.20 | 64.33 | 74.57 |

The combined build selected Compact automatically on both hosts. On the
4090 it loaded 1,696 GPU experts and preloaded 4,079 CPU experts. On the
5090 it loaded 2,560 GPU experts and preloaded 416 CPU experts. GPU
preload alone took 3.61 and 122.73 seconds respectively. The loader
credited 13.46 and 3.36 GiB after releasing source pages. These are
estimates from changes in available RAM. They do not isolate the cause
of the slowdown. On the 5090 Strata read more bytes during the two
requests and still finished sooner.

The combined build is the reference for the other engines. Input IDs
matched. Strata and llama.cpp generated different answers. Both
atomic-engine builds on the 5090 matched on all 384 output IDs. On the
4090 llama.cpp used greedy DSpark, lazy mapping and `--n-cpu-moe 39`.

## Method

The original baseline was atomic-engine at `0db72ac36`. The pre-PR variants used the same
source plus the [expert loading changes](../../models/ds41-r2.md#reading-experts-under-a-ram-limit).
The worker selected Auto B40, DSpark and dynamic expert replacement.
All runs used the same [GSQ-RCO IQ2_XXS weights and DSpark file](../../ds41-r2-weights.json),
16 CPU threads, an 8,192-token context, temperature zero and no prefix reuse.
Strata from package 0.2.46 (`d339af10`) used six experts and a DSpark
threshold of 0.5. Its outputs differed. This comparison measures speed
only. It does not establish equal quality.

Before each process, the runner evicted the eight weight files from the
guest or container file cache and checked page residency. Storage underneath
the guest could still be warm. Each process handled an 18-token warmup,
then a 41-token JSON request and a 52-token Python request, generating
128 tokens each. Generation divides 254 token intervals by the combined
generation time after the first token of each measured answer. Startup
ends at `READY`. Totals exclude pauses between requests. Each configuration
ran once. Longer prompts and sustained throughput remain unmeasured.

[Per-request measurements](requests.csv) include the warmup and output
hashes. The modes `auto1` and `auto2` identify serial and parallel reclaim.
The mode `auto3` adds automatic Compact selection to `auto2`.
Uppercase settings in the mode column have the prefix `STRATA_POLY_DS41_`
and value `1`. Each output hash covers the decimal output token IDs
separated by commas, with no trailing newline.
