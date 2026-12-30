# Desktop RAM and VRAM across two architectures on RTX 4070 Laptop

Native CUDA worker, Windows 11 Pro, 64 GB RAM and an 8 GiB card. One process per row.
The first four requests have the same lengths in every case. Resume is the fourth request,
a return to the first conversation after using another one. All four cases restored 3215 of 3296 tokens.

| Model | Context limit | RAM at READY | RAM at resume | GPU at resume | Parked at resume |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B AD-IQ2_XS | 4096 | 10.94 | 18.72 | 6.64 | 0.10 |
| Qwen4 35B AD-IQ2_XS | 32768 | 10.99 | 18.65 | 6.63 | 0.10 |
| Muse Glimmer 1.5 30B IQ2 | 4096 | 8.55 | 8.94 | 5.01 | 0.10 |
| Muse Glimmer 1.5 30B IQ2 | 32768 | 12.38 | 12.77 | 4.66 | 0.10 |

GiB. RAM is process working set, including reclaimable model pages. GPU is the whole-card increase
from immediately before launch. Parked is the engine's count of stored conversations in RAM,
already included in process memory. The automatic parking budget was 8 GiB throughout.

## Where the bytes went

**Muse.** The larger context changed Auto's placement before the first request. The prompt batch
went from 128 to 512, the KV mapping from 52 to 416 MiB and the number of feed-forward layers
on the GPU from 31 to 21 of 52. Pinned host weights increased from 2141 to 3130 MiB and the
extra CPU cache from 3957 to 5842 MiB. See the [placement calculation](../../../engine/src/poly/muse_auto.hpp)
and [host weight copy](../../../engine/src/poly/muse_cuda.cpp).

With just the two CPU IQ tile caches disabled at 32768, the working set at READY fell from
12674 to 6832 MiB at the same GPU placement. The first 3072-token read took 5294 versus
5254 ms and its generation phase took 1833 versus 1839 ms. Across five requests the sum of prompt and decode times was 18.60 versus 18.58 s. The cache had little visible benefit in
this short example. The native CPU kernel changes when the cache is off. Output parity, longer
generation and other processors need separate checks before changing any defaults.
Even with that cache off, around 3131 MiB of source FFN pages were resident alongside the pinned
weights. Those source pages are file backed and Windows can reclaim them.

**Qwen4.** The context limit alone barely changed the footprint. With 31744 tokens the KV mappings
grew from 110 to 748 MiB and the read allocated a temporary 1024 MiB host buffer. Cleanup released
that buffer. After the next two unrelated 256-token reads, the KV mappings were 748 then 110 MiB.
The [two-request policy](../../../engine/src/poly/engine.cpp) returned space to the expert cache,
which grew from 3709 to 4346 slots at trim. Three parked conversations then held 1677 MiB in RAM.
Another 316 MiB of pinned checkpoint staging remained allocated. The peak working set was 20.92 GiB.

At READY, 802 MiB of the 6806 MiB pinned expert mirror also had GPU slots. This helps feed
the GPU if prompt buffers displace the experts. Disabling the extra copies with
`STRATA_POLY_MIRROR_LENT=0` removed those 802 MiB from the mirror. The peak working set fell
by only 440 MiB, with more mapped file pages present. Across eight requests the sum of prompt
and decode times rose from 22.00 to 22.57 s. A memory-saving policy should price that trade-off.

File mappings explain much of the larger working set during chat. In the reduced-mirror run after the
first request, 10987 MiB of the mapped pages were the per-layer embedding table (PLE).
[Background warming](../../../engine/src/poly/qwen4.cpp) can touch pages while the snapshot runs.
These pages are reclaimable. This run explicitly selected mmap, so it cannot predict the behavior of
the direct reader or the launcher's automatic choice on a smaller PC.

## Sharing the desktop

Five seconds of idle time freed little GPU memory. The native `VRAM 2048` command asks for a
reserve, not a fixed amount to release. With Qwen4 at 32K, whole-card use fell from 7257.5 to
5543.5 MiB in the next snapshot. Resizing took 1756 ms and cut the expert cache from 4344 to
2476 entries. The next request reused 271 of the 272 tokens preceding its new input.
The reserve leaves fewer experts on the card. This experiment does not establish steady-state throughput.

Muse already had over 2048 MiB free in both cases. It reported a zero reserve and no resize.
The native INFO line advertises `vram_elastic=1` even though
[resize_card_cache](../../../engine/src/poly/engine.cpp) returns immediately without routed experts.
On CUDA `vram_used_mib=0` is a placeholder. Use an independent device counter.
The Python server also supports [idle unload](../../../terminal/serve/server.py), which stops the worker.
We did not run that server here.

## Method

Windows 11 Pro, i7-14700HX, 64 GB RAM, RTX 4070 Laptop 8 GiB, driver 621.47, CUDA 13.1.
One native atomic-engine process per run. No Python API server. These are synthetic memory probes,
one observation per case. The model weights, compute paths and prompt batch policies differ.
Times in the [results](results.csv) provide context only.

Each process starts a 3072-token prompt, appends its output plus 128 tokens, switches to a different
1536-token input and resumes the first conversation with another 64 tokens. Qwen4 at 32K also reads
31744 tokens, waits five seconds and reads two unrelated 256-token prompts. We wait five seconds after
the last answer, request a 2048 MiB VRAM reserve for the rest of this process and append another 64
tokens. Each generation requests 16 greedy tokens. The native cache defaults are active.

Windows process counters and global GPU memory were sampled about every 100 ms. Snapshots follow READY
and DONE by at least 650 ms. CUDA and OS caching, other programs and delayed cleanup can affect the numbers.
The OS and GPU snapshots at exit are two seconds after process termination.

* All memory fields in the CSV are MiB. `ws` and `peak_ws` are the process working set and its lifetime peak.
  `private` is private commit. It can include allocations outside the current working set.
  `mapped` counts virtual ranges mapped from the model. `mapped_valid_est` estimates how much of those
  mappings was valid by sampling one page per 64 KiB with QueryWorkingSetEx. These measures overlap.
* `available_drop` is the change in system-wide available RAM from the pre-launch sample, positive for
  less available. `gpu_delta` is the change in NVML used memory for the whole card. `gpu_free` comes
  from NVML too. The engine reports free memory against its own budget, which can differ on Windows.
  Minima and maxima are sampled from the preceding interval. Brief spikes may be missed.
* [Counters](counters.patch) run during cleanup at startup and after each answer.
  `mirror` includes the pinned copies of off-card experts (`cold`), copies of experts also in GPU slots
  (`both`) and spare space. `marks` is extra pinned checkpoint staging. `residual_before_free` is
  the intermediate layer buffer just before its release. `parked_mib` counts parked conversations only.
* `kv_vmm`, `arena`, `prompt_work` and `stage_vmm` cover the engine's virtual memory mappings
  for attention, experts, temporary computation and uploads. `pool` is the available pool of physical
  allocation handles held by the process. Zero for a mapping tells us nothing about allocations made
  outside that path. Do not add these fields to NVML or Windows working set values.
* [Selected worker messages](selected.txt) group stderr and stdout separately within each run.
  `INFO` and `CSTAT` give the initial configuration and cache changes.
  The `VRAM` reply gives the actual reserve and expert slots after the request.
  `reused` is the input token count restored by the engine.

## Reproduce

Use a disposable checkout of `b563bd21f`, a clean 64-bit Windows Python 3.12 environment with the CUDA
runtime and NVML on PATH, and the [CUDA build settings](../2026-12-29-qwen4-pcie/) including the Qwen4
expert profile. Set QWEN_GGUF and MUSE_GGUF to the two model paths. Run in a directory with no earlier
outputs. The native VRAM request is local to the benchmark process.

```powershell
$bench = 'docs/bench-results/2026-12-29-desktop-memory'
git apply "$bench/counters.patch"
cmake --build build --target strata-poly
python "$bench/memory.py" q32 qwen 32768 base
python "$bench/memory.py" m4 muse 4096 base
python "$bench/memory.py" m32 muse 32768 base
python "$bench/memory.py" q4 qwen 4096 base
python "$bench/memory.py" leanM muse 32768 notile
python "$bench/memory.py" leanQ qwen 32768 nolent
python "$bench/summarize.py" q32 m4 m32 q4 leanM leanQ
```

The exact files were `Qwen4-35B-A3B-AD-IQ2_XS.gguf` (24229947680 bytes) and
`Muse-Glimmer-1.5-30B-GSQ-RCO-7460M-IQ2_XXS_XS.gguf` (7459970848 bytes).
For Qwen4 we selected `--ple-io mmap`. Muse used `--auto`. The reduced-cache runs additionally
group valid pages by tensor offsets using [parts.py](parts.py). It assumes the full file is mapped
at offset zero. Working set sampling precedes the scan, so they can differ during warm-up.
We did not simulate RAM pressure, run another GPU application or measure additional architectures.
