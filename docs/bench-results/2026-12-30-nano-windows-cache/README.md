# NemoChonk Nano IQ2_M cache on Windows CUDA

On this RTX 4070 Laptop, atomic-engine with automatic memory balancing
went from **9.36 to 10.77 generated tokens/s** after packing each layer's
permanent allocations together. The median time for the complete request
fell from 3.96 to 3.58 seconds. See also the [other models and PCs](comparison.md).

| Configuration | Batch | Slots per bank | Prefill tok/s | Generation tok/s | First token ms | Completion ms |
|---|---:|---:|---:|---:|---:|---:|
| Previous Auto | 512 | 3 | 166.75 | 9.36 | 1536 | 3955 |
| Packed Auto | 512 | 10 | 177.06 | 10.77 | 1446 | 3581 |
| Memory off, control | 1024 | 7 | 176.72 | 10.03 | 1449 | 3741 |

The first two rows isolate the layout change. The off control also changes
batch selection. The loader still reserves 1536 MiB and checks live free
VRAM after allocating fixed tensors. Fewer allocations left room for
544.7 instead of 163.4 MiB of experts. The median count of CPU projections
fell from 11014 to 8978. Cached GPU projections rose from 1866 to 3902.
We did not measure the individual contributions of allocator rounding
and fragmentation. The reported cache size depends on available memory.

## Method and limits

Windows 11 Pro, Core i7-14700HX, 64 GiB RAM, 8 GiB GPU, driver 621.47,
CUDA 13.1.80 Release, flash_next, 89-real, STRATA_POLY_NEMOCHONK=ON.
[Nano 95B A7B Preview IQ2_M](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/tree/bdfb367d5cc359c787bd7a92492c6751d737915c/NemoChonk-Nano-95B-A7B-Preview-IQ2_M),
SHA-256 `c2dd934ffc6a39a110ba631eacce42eba028d86d7238b731d33153f4380ebd02`.
16 AVX-VNNI workers, streamed IQ, lookup depth three, no external draft,
4096 context, temperature zero. Each row used one fresh process and one
warm-up, then the same three synthetic 256-token prompts with 24 output
tokens each. Medians use the worker prompt timer and 23 client-side
intervals from first to last token. The results are in run order.
The emitted IDs matched on all four prompts including warm-up.
These short repetitive replies benefit from lookup. This is a timing
check only. We did not compare logits, assess quality or run other
hardware, operating systems, model families or quantizations with this patch.

We excluded [earlier series](runs/busy/) because other compilation jobs
overlapped the timings. The two layout-only startup checks used the GGUF
header and sparse placeholder data. All inference used the full verified file.
The separate [pressure probe](runs/nano-pressure.stderr) raised the reserve
for one idle observation. The actual upload allocation fell from 82.5 to
41.25 MiB and returned to 82.5 MiB after cancellation. Free memory went
1594 → 1636 → 1594 MiB. KV stayed at 80 MiB. The repeated prompt matched
before, during and after the reduction. Probe timings were excluded.

## Reproduction

Use the b563bd21f working tree with the local CUDA Auto changes.
[The patch](packing.patch) captures the difference between the two builds.
In a disposable copy save the worker before applying it as `build/base.exe`
and afterwards as `build/candidate.exe`. [Executable hashes](runs/binaries.txt)
are included. Follow the [pressure build instructions](../2026-12-30-cuda-memory-auto/)
for `build/probe.exe` and use the same instrument.py and probe.py from that directory.
With the scripts in the build parent, run

```text
python bench.py nano.gguf baseC packedC offC
python probe.py nano pressure nano.gguf
python summary.py results
```
