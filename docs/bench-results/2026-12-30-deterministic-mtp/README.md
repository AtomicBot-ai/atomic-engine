# Deterministic MTP and prefix reuse on RTX 4070 Laptop

On Qwen4-35B-A3B AD-IQ2_XS, atomic-engine generated 31.5% more tokens
per second with native MTP in `--deterministic` mode. A fresh prompt took
10.8% less time to finish despite 5.4% slower prefill. An immediate repeat
took 24 ms to the first token and 744 ms to finish.

| Median | Previous deterministic | With MTP and prefix reuse | Change |
| --- | ---: | ---: | ---: |
| Fresh prefill, tok/s | 1232.12 | 1166.02 | −5.4% |
| Generation, tok/s | 63.92 | 84.04 | +31.5% |
| First token, ms | 837.71 | 883.61 | +5.5% |
| Completion, ms | 1828.37 | 1631.34 | −10.8% |
| First token on repeat, ms | 831.00 | 23.86 | −97.1% |
| Completion on repeat, ms | 1756.89 | 744.49 | −57.6% |

The new worker accepted 218 of 238 proposals across the six fresh requests.
The previous worker had 4182 expert slots on the GPU. With MTP it had 3846.
Each count was stable across the two starts of that build. These numbers
measure the combined change, including placement, snapshot cost and differences
in generated text. They cannot isolate the cost of the snapshots.

## Repeatability

The new worker matched all 64 output IDs and the accepted and proposed
counts in all eight paired cases across starts. These include the warmup
and an immediate repeat. Each repeat also matched its first read within
the same process. The old worker matched its five paired cases.
Comparing the two builds, p1 and p2 matched, p0 differed at token 4 and
p3 differed at token 1. Enabling MTP can change answers. Compare results
with the same settings, build, hardware and expert placement.

The worker reuses only a checkpoint with the same read boundaries as a fresh
prompt. Changing the final token still allows reuse of the first 1023 tokens.
For the two longer inputs the first 2128 tokens match. The worker restores
2048 and reads 256. Each row below compares one cold and one warm request
in the new build. Each pair produced identical tokens and draft counts.

| Case | Input | Reused | First token from scratch, ms | First token with reuse, ms |
| --- | ---: | ---: | ---: | ---: |
| Changed last token | 1024 | 1023 | 878.49 | 23.90 |
| Longer prompt | 2304 | 2048 | 1672.95 | 525.88 |
| Other branch | 2304 | 2048 | 1623.14 | 517.36 |

## Method

Windows 11 Pro, RTX 4070 Laptop 8 GiB, Core i7-14700HX and 64 GB RAM.
Both Release workers were built for SM89 with CUDA 13.1 from the working
tree based on b563bd21f. Both used the bundled `qwen4exp-40x256.prof`,
13 CPU workers, memory-mapped PLE, 4096 context tokens and no automatic
memory balancing. MTP used a maximum window of eight in the new worker.
The previous worker disabled drafting and read every prompt from scratch.

We ran previous, current, current, previous in fresh processes.
Each launch had one warmup, three distinct prompts of 1024 tokens and
an immediate repeat of the third prompt. Each request used temperature
zero and forced 64 tokens. Fresh medians cover six observations per build,
repeat medians two. Startup is excluded. Prefill uses the worker's read
time from `DONE`. Generation divides 63 intervals by elapsed time between
the first and last token on stdout. First token and completion use the
client clock from sending `GEN` to the first token and `DONE` respectively.
The new worker also ran the changed and longer inputs in different orders
to compare cached and fresh answers. These extra cases are excluded from
the speed medians.

For a reproduction, build `strata-poly` from this tree and keep the
executable as `build/strata-poly.exe`. In a separate copy of the same
tree apply [baseline.patch](baseline.patch) to restore the previous CUDA
path, build with the same options and copy that executable to
`build/baseline.exe`. Put the profile alongside both executables. Set
`QWEN_GGUF` to the GGUF file. From a clean working directory with this
`build` folder run [bench.py](bench.py) by path from the repository,
then run `python path/to/summary.py .`. The script uses the
[earlier prompt generator](../2026-12-29-memory-speed/measure.py).
To inspect the saved results here run `python summary.py runs`.

This small sample checks token sequences. It does not measure answer quality.
Only the Windows CUDA worker was timed. Synthetic Metal tests exercised
prefix reuse on LFM2 MoE and Qwen3.5 MoE. Nano, HIP, SYCL, multi-GPU
and cancellation were not measured.
