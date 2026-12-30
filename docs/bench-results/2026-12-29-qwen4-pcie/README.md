# Qwen4-35B-A3B prefill over PCIe on RTX 4070 Laptop

The largest measured transfer was the intermediate state passed between layers.
With automatic expert placement the GPU received and sent the following volumes before the first token.
All volumes are GiB. RX and TX come from NVIDIA counters. State and expert uploads come from the engine.

| Input | RX | TX | State both ways | Expert uploads | First token |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 18.81 | 13.09 | 20.25 | 5.82 | 4.18 s |
| 32768 | 54.88 | 50.31 | 81.00 | 6.38 | 15.99 s |

## Keeping the state in VRAM

The [experimental patch](vram.patch) uploads the input once, keeps all packs in GPU memory and frees the buffer after the read.
Only compare rows within each fixed cache size. The host and VRAM runs used identical sets of experts within each pair.

| Input | Fixed experts | State storage | Extra VRAM | RX | TX | First token |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 8192 | 3000 | RAM | 0 | 19.29 | 13.08 | 4.15 s |
| 8192 | 3000 | VRAM | 256 MiB | 7.92 | 0.89 | 3.83 s |
| 32768 | 3000 | RAM | 0 | 54.66 | 49.89 | 15.47 s |
| 32768 | 1280 | RAM | 0 | 56.42 | 50.10 | 15.74 s |
| 32768 | 1280 | VRAM | 1024 MiB | 11.14 | 1.33 | 15.01 s |

Combined traffic fell by 72.8% at 8K and 88.3% at 32K. Time to first token fell by 7.8% and 4.6% in these runs.
All eight generated token IDs matched at each input size. We did not compare logits or measure run-to-run variance.

At 32768 tokens with 3000 experts the prototype refused the allocation. CUDA reported 352 MiB free.
The buffer needed 1024 MiB plus a 512 MiB safety margin. We used 1280 experts for both sides of the 32K comparison.
A smaller expert cache can slow subsequent generation. This experiment measures prompt reading only.

## Method

One run per cell on Windows 11 Pro, i7-14700HX, 64 GB RAM, RTX 4070 Laptop 8 GiB, PCIe 4.0 x8, driver 621.47.
Built atomic-engine from `b563bd21f` with the added diagnostic, CUDA 13.1, Release, `q4_lite`, `89-real`.
Qwen4-35B-A3B-AD-IQ2_XS.gguf SHA-256 `25aeccd8ed49780348d9f926efc6c87090d09f29e73f61d256cbf6a2be580f52`.
Built-in expert profile, MTP on, context 33792, prompt batch 1024, PLE mmap. Each process warmed up on 256 tokens.
The prompts are synthetic code and logs with no prefix reuse. Input hashes cover the comma-separated token IDs.
TTFT starts at the native GEN write and ends at the first T line. It excludes model load and tokenization.

* [runs.jsonl](runs.jsonl) contains one record per completed request with the model path shortened to the filename.
  NVML samples are time in seconds, GPU RX and GPU TX. Sum consecutive differences modulo 2³² separately for each direction.
  Fields 198 and 197 cover the whole GPU, including background traffic. The first and last samples bracket TTFT.
  A 256 MiB CUDA upload increased RX/TX by 305657000/32671000 bytes. A download increased them by 168000/294848000.
* [stderr.txt](stderr.txt) has selected engine lines. `STRATA_POLY_PREFILL_PCIE=1` reports requested copies in a completed
  single-GPU CUDA layer-major read, excluding co-reads and tiled reads. Here the last token runs separately.
  Each of the other tokens has 32768 bytes of state. With more than two packs the host path uploads it 41 times
  and downloads it 40 times. The expert column counts tracked uploads during this read, excluding cache swaps.
  The two sources overlap. Do not add them. [results.csv](results.csv) gives byte totals and both timings.

## Reproduce on a dedicated Windows GPU

Use a disposable checkout with this diagnostic. Set QWEN4_GGUF to the model path and put the CUDA runtime on PATH.
Build the CUDA target in build/ and copy terminal/data/profiles/qwen4exp-40x256.prof next to the executable.
Run from the root with a clean environment. Keep the two Python files together. The prototype is for this case only.

```powershell
$bench = 'docs/bench-results/2026-12-29-qwen4-pcie'
python "$bench/measure.py" normal 0 8192 32768
git apply "$bench/vram.patch"
cmake --build build --target strata-poly
python "$bench/measure.py" host 3000 8192 32768
python "$bench/measure.py" vram 3000 8192
python "$bench/measure.py" host32 1280 32768
python "$bench/measure.py" vram32 1280 32768
```

The example omits the failed 32K attempt after the 8K VRAM run. Each tag writes a new log and JSON per input size.
Check for the same cache hash within each pair, the expected PCIE_BENCH allocation and zero residual downloads in the VRAM arm.
