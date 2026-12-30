# Muse Glimmer and NemoChonk Nano in the Linux CUDA 13 release candidate

We used one unsigned atomic-engine 0.1.66 archive on two rented Vast.ai machines.
The 4090 ran the accelerated path. The 3070 used the existing Muse path.
The release archive passed its manifest, dependency and CUDA kernel checks.
No build was published.

| RTX 4090, Auto at 4,096 context | Control prefill | New prefill | Wall time to first token | Wall time to completion |
| --- | ---: | ---: | ---: | ---: |
| Muse Glimmer 1.5 IQ2_XXS_XS, 1,025 tokens | 2,123 tok/s | 2,368 tok/s | 483 → 433 ms | 917 → 871 ms |
| NemoChonk Nano IQ2_M, 1,024 tokens | 854 tok/s | 2,370 tok/s | 1,200 → 432 ms | 1,452 → 682 ms |

These are medians of three fresh synthetic prompts after warm-up, up to 64 output
tokens, temperature zero. We used the normal stop tokens. One Muse prompt ended
at eight tokens in both runs. The five paired requests per model (including
warm-up and one 2,049-token input with a 128-token limit) matched on every emitted
ID. This unmodified binary does not export logits. Timings exclude loading.
The control ran first. For Muse we disabled `STRATA_MUSE_FAST_PREFILL` and for
Nano we set both `POLY_NANO_IQ_STREAM` and `POLY_NANO_IQ_PREFILL` to zero.
Both runs used `--serve --auto`. The control is the same executable with
the earlier plan selected. This comparison does not isolate a single kernel.

## Conversation and cancellation

We rendered a table of items and dock numbers with each model's tokenizer
and chat template. We asked for item 037, then item 145, then the first
answer. The expected sequence was 3, 6, 3. Each turn included the previous
visible answers. We allowed 384 generated tokens per turn.

- Muse returned 3, 6, 3 in ordinary Auto on both cards and with DFlash2
  and a separate selector on the 4090. On the 4090, ordinary Auto read
  2,163 tokens on the first turn and just 26 on each follow-up.
- Nano returned 4, 5, 5 on the 200-row table with both plans. All three raw
  token sequences matched. On the 660-row table (6,626 input tokens on
  the first turn), both plans returned 4 and 5, then hit the 384-token limit on turn three.
  Both plans emitted identical IDs on every turn. This test exposes a problem
  with the answers on this task, with no evidence of a regression from faster
  prefill. It does not distinguish the model, quantization, template or runtime
  as a cause.

We sent STOP 75 ms after RESUME on a fresh 3,600-token prompt and separately
after the fourth generated token. Each worker reported cancellation and
answered the follow-up with the original IDs. These are individual events.
Muse took 15 ms and 13 ms on the 4090 and 97 ms and 40 ms on the 3070.
Nano on the 4090 took 676 ms during prefill and 8 ms during generation.
Nano finished 2,048 input tokens before reporting the prefill cancellation.
In deterministic mode it took 781 ms. We did not measure control STOP latency.

## Memory pressure

A separate CUDA context on the 4090 left 619 MiB free for Muse. Its first
deterministic test reused 1,024 rows, so we also sent a fresh 1,025-token
prompt in ordinary Auto under pressure and another after releasing the
allocation. Both matched their original 64-token outputs.

Nano Auto had 717 MiB free with the second context open and kept the same
weights and output IDs. We saw no cache reduction in this mode with lookup
enabled. In deterministic mode, Nano had already retired one 41.25 MiB
upload buffer at startup. Free VRAM remained below the 1,536 MiB reserve
even after the second context closed. To test recovery, we held 768 MiB
before starting a separate deterministic worker and released it after
the first request. The worker restored the buffer after the quiet period.
Both 64-token answers matched. This demonstrates partial relief. It does
not establish that every reserve deficit can be covered.

All 14 worker processes exited normally across 77 requests including
cancellations. No crash or GPU out-of-memory error was observed.

## Reproduction and limits

- Linux CUDA 13.0.2, Ubuntu 22.04, portable `flash_next`, Nano enabled,
  SM 75, 86, 89 and 120 with compute 120 PTX. We followed the Linux packaging
  commands in `.github/workflows/atomic-engines.yml` with CMake 3.31.6, 18
  build jobs, no compiler cache and the pinned Maya dependency built in parallel.
  Sources were the working tree at `b563bd21f` including local changes.
  The manifest revision alone does not identify this uncommitted candidate.
- Archive SHA-256 `0c9fe752b3bc574e96e54ab896284f7e34e43511adec364773a751bd6363da8a`.
  Unpacked worker SHA-256 `d705a659d56f0c6444700993448f539bd80a71a8cbad622bdc28f36f9640e67c`
  on both machines. The 24 GiB RTX 4090 used a Threadripper PRO 7995WX
  and driver 610.57.04. The 8 GiB RTX 3070 used a Core i3-10100F and driver
  595.91.07. Muse placed 50 of 52 FFN layers on the 3070, using batches of 32.
- Use the [same GGUFs and selector](../2026-12-30-muse-nano-auto/).
  From the repo root, unpack the archive into `pkg/`. Put Muse in the root,
  Nano at `nano.gguf`, and the selector at `assets/selector.bin`.
  Put a hard link to Muse plus its DFlash2 GGUF in `with-draft/`.
  Run [measure.py](measure.py) from the root with `PYTHONPATH=.`, model and
  mode, for example `PYTHONPATH=. python3 docs/bench-results/2026-12-30-muse-nano-release/measure.py nano auto`.
  The filenames in [runs](runs/) give the two arguments. Use separate
  directories per GPU. Muse pressure uses the earlier Muse Auto results.
  Pressure runs need an exclusive disposable GPU. They allocate VRAM.
  Run `python3 summary.py runs/4090 runs/3070` from this folder to read the logs.
- These checks cover one process at a time, two models and two GPUs.
  We did not exhaust system RAM, force a driver OOM, run a soak test,
  test the HTTP server, or validate Windows, Mac, HIP or SYCL builds.
