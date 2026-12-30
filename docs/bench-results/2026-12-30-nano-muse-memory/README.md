# Idle memory balancing for NemoChonk Nano and Muse Glimmer on CUDA

All 16 requests on the evaluated builds matched their baseline within each
placement, including the 32 output IDs while a buffer was missing and after
its return. These are greedy output checks on synthetic inputs. We did not
compare logits or test quality.

## Memory

* **NemoChonk Nano 95B A7B IQ2_M, RTX 4090 24 GB**. With 17064 MiB of
  expert weights on the GPU, the worker advised the OS that it could discard
  8192 MiB of clean source pages. Process RSS fell from 27327 to 19135 MiB.
  Another CUDA context left 1163 MiB free on the card. The worker released
  one 41.25 MiB upload buffer, raising free VRAM to 1205 MiB. This helped
  but could not cover the whole deficit. After the context closed, the
  buffer returned. Expert and KV sizes stayed fixed.
* **Muse Glimmer 1.5 30B GSQ-RCO-7460M-IQ2_XXS_XS, RTX 3070 8 GB**.
  Auto placed all 52 FFN layers on the GPU. The RAM probe found no CPU
  tiles to release. To exercise offload, we then fixed 31 GPU layers and
  enabled AVX-VNNI. Source page advice reduced RSS by 2142 MiB. Dropping
  one matrix of packed tiles reduced it by another 62.8 MiB. The tile
  cache went from 3957.8 to 3895.0 MiB and back. The 2141 MiB of pinned
  weights stayed available throughout.

We injected a higher RAM reserve for a single idle decision at a time
with [pressure.patch](pressure.patch) on the candidate workers. This
simulated a shortfall without filling the host. The reductions are actual
process measurements. Linux may keep clean file pages in the page cache,
so the RSS drop cannot be counted as additional free system RAM. GPU pressure
was real. Initializing the second CUDA context alone crossed the threshold,
so the probe needed zero additional allocation bytes.

The first Nano candidate released the buffer but failed to restore it.
Free space recovered to 1596.6 MiB. The previous checks required both a
64 MiB margin and room for two buffers above the 1536 MiB reserve. The
final build checks the retired buffer's exact size plus 8 MiB for rounding,
waits at least five seconds without observed pressure and checks again
before allocation. It left 1554.6 MiB free after recovery. Other cache
allocations keep their previous thresholds. The incomplete first attempt
is saved as `nano-after`, the full cycle as `nano-final`.

## Timings

Medians of three fresh 512-token inputs per worker, before any pressure.
The first request warmed the worker. Prefill uses worker prompt time.
Generation uses the 31 intervals between the first and last token.

| Placement | Prefill tok/s before → after | Generation tok/s before → after | Request ms before → after |
| --- | ---: | ---: | ---: |
| Nano Auto | 433.4 → 536.3 | 40.5 → 39.5 | 1948 → 1741 |
| Muse Auto | 297.1 → 295.2 | 42.5 → 42.4 | 2454 → 2466 |
| Muse 31/52 | 87.4 → 86.8 | 6.49 → 6.49 | 10635 → 10680 |

With the same input (seed 2), Nano took 1741 ms initially, 1885 ms with
one upload buffer and 1642 ms after recovery. Hybrid Muse took 10680,
10680 and 10708 ms. These are single observations. The baseline ran first
and compilation overlapped some baseline measurements. The Nano prefill
difference cannot be attributed to the memory manager. One Muse launch
failed before READY while another worker was starting. We collected
its replacement with exclusive GPU use.

## Reproduction

Two Vast.ai Linux hosts, CUDA 12.8.1 devel Ubuntu 22.04, Release builds
of atomic-engine from b563bd21f with the existing working tree changes.
Nano used an EPYC 7713, 16 CPU expert threads and SM89. Muse used a Core
i5-12400F, 11 worker threads and SM86. The final combined build on SM89
includes additional guards for host limits, Windows commit and mixed
compact tiles, plus the Nano recovery fix. The SM86 runs preceded those
guards. Only Linux CUDA inference was measured.

Build the worker target from each source copy using the matching
architecture, with Nano enabled for the 4090. Apply the pressure patch
only to the candidate. Use a clean directory with the baseline executable
at `build/base`, the candidate at `build/final` and the model path in
a one-line file named `name`. Use one worker at a time.

```sh
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89-real \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_POLY=ON \
  -DSTRATA_POLY_NEMOCHONK=ON -DSTRATA_BUILD_TESTS=OFF
cmake --build build --target strata-poly
```

Run [measure.py](measure.py) with arguments `nano base before` then
`nano final final` on the 4090. For Muse use `muse base before`,
`muse final after`, `muse base hybrid-before`, `muse final hybrid-after`.
Both builds use `STRATA_POLY_MEMORY=auto`, `--auto --deterministic`,
4096 context and temperature zero. Muse has prefix reuse disabled.
The [records](runs/) contain worker timing, IDs and selected stderr lines.
Use `python3 -B summary.py` in this directory for offline comparisons.
Unmeasured cases include STOP during staging, draft models, other
quantizations, adaptive CPU splits, Metal and Windows.
