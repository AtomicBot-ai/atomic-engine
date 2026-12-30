# Automatic CUDA memory balancing on Windows and Linux

These are targeted checks of atomic-engine's native single-card worker. They cover
an idle memory decision, a cancelled generation and the next request. The results
do not establish a speedup or a quality score.

## Observations

* **Windows 11 Pro, RTX 4070 Laptop 8 GiB, Core i7-14700HX, 64 GiB RAM.**
  Muse Glimmer 1.5 30B GSQ-RCO-7460M-IQ2_XXS_XS used AVX-VNNI and 31 of
  52 FFN layers on the GPU with adaptive overlap. Under simulated RAM pressure,
  advising clean pages reduced the working set from 8,912 to 6,770 MiB.
  Releasing one CPU matrix saved another 62.8 MiB. The tile cache went from
  3,957.8 to 3,895.0 MiB and back. The pinned source remained available.
* **Same Windows machine, Qwen4 35B AD-IQ2_XS, MTP window 8.**
  With a simulated VRAM shortfall, available memory rose from 396 to 668 MiB.
  The first idle refill consumed 64 MiB. In the first attempt another request
  refilled most of the cache before the idle deadline. The harness waited for
  an idle event and timed out. The recorded check leaves the worker idle until
  the first refill. Greedy tokens varied even between repeated prompts in the
  control with idle balancing off. This is ordinary adaptive mode.
* **Ubuntu 22.04 container, RTX 4080 16 GiB, EPYC 7742.** Muse used all 52
  FFN layers on the GPU. There was no CPU tile cache on this processor.
  A separate run with 31 layers on GPU and CUDA streaming reduced process
  RSS from 4,898 to 2,756 MiB by advising clean source pages. Changes to RSS
  do not measure free physical RAM returned to other programs.
* **Same Linux machine, NemoChonk Nano 95B A7B IQ2_M.** The first build
  used 158 slots per mapped bank, 16 CPU expert threads, streamed batch 2,048
  and lookup depth 3. It released one 41.25 MiB upload buffer at startup,
  leaving 1,182 MiB free, below the 1,536 MiB reserve. A second process holding
  768 MiB before launch reduced the initial cache size. Closing its CUDA
  context after cancellation allowed the buffer to return in that run.

### Nano startup headroom

The next two builds ran on a second rental of the same RTX 4080 host.
The loader checked live memory after allocating fixed weights and before
allocating the cache. With CPU experts enabled, the cache cannot change
during inference because a miss can switch a projection to the CPU.
That makes it possible to give all banks one shared allocation.

| Linux IQ2_M, lookup depth 3 | Slots per bank | Expert cache MiB | Free MiB at READY |
| --- | ---: | ---: | ---: |
| Initial | 158 | 8,606 | 1,140 |
| Live reading, separate allocations | 150 | 8,170 | 1,484 |
| Live reading, combined allocation | 150 | 8,170 | 1,584 |

With separate allocations, the buffer was already gone before the pressure
test started. The recovery check timed out. With the combined allocation,
the worker started with both buffers. An external CUDA allocation then left
1,279 MiB free. Retiring one buffer raised that to 1,321 MiB. The worker
restored it after cancellation and release of the other CUDA context.
There were 1,584 MiB free again. The reserve is a target, and a competing
process can consume more memory than the manager can reclaim.

### Nano on Windows

The same IQ2_M model on the Windows laptop used 16 AVX-VNNI threads and
lookup depth 3. The first plan picked 1,024 rows, leaving no expert cache
after the live memory check. The worker returned 41.25 MiB but the retry
timed out. Available VRAM was 1,582 MiB, below the 1,585.25 MiB needed
for the reserve, the buffer and allocator slack.

The last change budgets one token's routed experts before accepting a
wide automatic batch. This selected 512 rows and three slots per bank
(163.4 MiB). Under simulated VRAM pressure, free VRAM went from 1,582 to
1,624 MiB and back. The two upload buffers used 82.5 → 41.25 → 82.5 MiB.
KV stayed at 80 MiB. Cancellation and the subsequent request succeeded.
The last batch selection change ran on Windows. The Linux GPU runs preceded
this change and the 16 GiB plan had ample room for the same 2,048 rows.

All completed 24-token Nano responses on both systems matched the same prompts
with balancing off. Muse's 24-token responses also matched within each tested
configuration. We compared output IDs only.

## Timing samples

One fresh 256-token prompt after warm-up, 24 greedy output tokens, context
4,096. Times in milliseconds for the same worker binary with
`STRATA_POLY_MEMORY=off` and `auto`. The latter includes stderr reporting.
Prefill uses the worker timer. Streaming covers the 23 intervals between
the first and last token. The control ran first except on Windows Qwen4
and the last Windows Nano build. Single samples include
timing noise, and the Qwen4 replies differed.

| Initial build | Prefill off → auto | First token off → auto | Streaming off → auto |
| --- | ---: | ---: | ---: |
| Windows, Muse | 730 → 747 | 735 → 750 | 2,172 → 2,156 |
| Windows, Qwen4 | 274 → 282 | 281 → 297 | 282 → 235 |
| Linux, Muse | 198 → 198 | 199 → 199 | 310 → 311 |
| Linux, Nano | 387 → 400 | 387 → 401 | 219 → 219 |

With the combined allocation on Linux, the fresh Nano prompt took 385 ms
with balancing off and 360 ms with balancing on, before external pressure.
First token times were 385 and 361 ms and streaming took 228 and 220 ms.
The off case retained 158 slots per bank. The two placements can have
different hit rates on other inputs.

On the last Windows Nano build, silent default versus `off` took 1,515
versus 1,514 ms for prefill, 1,516 versus 1,515 ms to first token and
2,250 versus 2,079 ms for streaming. The complete request took 3,766
versus 3,594 ms. The control used 1,024 rows and seven slots per bank.
This sample shows a cost to the smaller cache. In the pressure build
with one upload buffer, the repeated input took 1,999 ms for prefill.

## Reproduction and limits

[Records](runs.jsonl) include executable hashes, selected memory snapshots in
bytes and the token IDs. The source was the working tree at b563bd21f including
local changes. Windows used CUDA 13.1.80 and driver 621.47. Linux used CUDA
13.0.2 and driver 595.112.07. Both used Release, `flash_next`, `89-real`
and `STRATA_POLY_NEMOCHONK=ON`. Linux also used `STRATA_PORTABLE=ON`.
Only the worker target was built. We did not package a release.

In a disposable copy save the worker as `build/candidate` (add `.exe` on
Windows). Only for the pressure modes run [instrument.py](instrument.py),
rebuild and save that executable as `build/probe`. The probe raises a reserve
for one sample when it finds a signal file. No such code is in the candidate.
The page advice, buffer releases and restores are real.

Use [probe.py](probe.py) with the model label, mode and GGUF path, e.g.
`python probe.py muse off /models/Muse-Glimmer-1.5-30B-GSQ-RCO-7460M-IQ2_XXS_XS.gguf`.
Use a fresh results directory per build and host. `plain` leaves the memory
variable unset. `off` and `auto` set it explicitly. Use the same GGUFs as in
[the earlier CUDA runs](../2026-12-30-muse-nano-auto/), with no external
drafter next to the model. The `staged` label fixes Muse to 31 layers on GPU
and disables CPU FFN. The `recovery` and `load` modes allocate real GPU memory
in the parent process and are for an exclusive Linux test machine only.

We did not compare logits or run the HTTP server, other model families,
multi-GPU configurations, external drafters or non-CUDA backends. Qwen4 was
only exercised on Windows. The 256-token prompts did not run the optional
512-row Muse feed-forward kernels. Their acceleration remains unverified here.
