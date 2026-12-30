# atomic-engine r21 benchmark notes

The only runs here built from the [r21 tag](https://github.com/AtomicBot-ai/atomic-engine/tree/atomic-v0.1.66-r21) are the two long-context requests. The other comparisons test changes during development. None is a direct r17 versus r21 comparison.

## Qwen4

[Per-request timings](qwen4.csv) from [PR #36](https://github.com/AtomicBot-ai/atomic-engine/pull/36) compare the previous development Auto profile with the direct cache profile at `8c6c8bee6`. Both ran Qwen4-35B-A3B AD-IQ2_XS on Windows 11 Pro, CUDA 13.1, RTX 4070 Laptop 8 GiB, Core i7-14700HX and 64 GiB of RAM.

Both used `--auto --lock-experts`, FP16 KV, an 8,192-token context, prompt batch 3,136, a 512 MiB VRAM reserve and embedded MTP with a four-token window. The earlier profile skipped direct caching. The updated worker reported 1,275 extra slots across 41 layers including MTP. It held a 9.9 GiB pinned copy in host RAM.

| Metric | Previous | Direct cache |
| --- | ---: | ---: |
| Median prompt time, three 3,135-token inputs with 16-token replies | 1,648.3 ms | 1,278.4 ms |
| Generation, three 257-token replies | 77.12 tok/s | 87.49 tok/s |

Each process ran one excluded warm-up, then six greedy requests without prefix reuse. The three longer replies followed prompts of 103, 3,135 and 173 tokens. Divide their 768 output intervals by total generation time (`tg_ms` in milliseconds converted to seconds). The short outputs matched. The longer outputs differed. These rates measure the whole profile on this workload.

The [separate memory pressure check](../2026-12-30-cuda-memory-auto/README.md) used the same laptop with a 4,096-token context and MTP window 8. The probe raised the reserve temporarily. Free VRAM rose from 396 to 668 MiB. The first idle refill used 64 MiB. The result measures memory returned under a simulated shortfall.

## MICRO and expert caching

[Per-task records](deepseek.csv) cover three paired experiments with development builds of atomic-engine R2 on Linux CUDA 13. They used DeepSeek V4.1 Flash 1214 GSQ-RCO IQ2_XXS, Engram IQ4_NL and DSpark MXFP4. Each comparison kept the GPU and host fixed.

| Series | GPU and CPU | RAM limit | Change | Generation, tok/s | Mean request time | Correct final answers |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| rylong | RTX 5090 32 GiB · Ryzen 9 9950X | 120.4 GiB | All six experts → MICRO B40 | 31.22 → 46.41 | 25.32 → 22.97 s | 29 → 29 |
| all32 | RTX 4090 24 GiB · EPYC 7K62 | 279.1 GiB | All six experts → MICRO B40 | 24.19 → 35.17 | 35.21 → 32.01 s | 31 → 28 |
| swap40 | RTX 5090 32 GiB · Ryzen 9 9950X | 120.4 GiB | B40, expert replacement during verification off → on | 47.40 → 50.84 | 22.49 → 21.19 s | 29 → 29 |

Each mode ran one answer per task on eight Python, eight SQL, eight JSON and eight logic tasks. Prompts had 117–267 tokens. The context was 8,192, with up to 2,048 new tokens including reasoning and the end marker. Temperature was zero. Requests did not share conversation history. The file cache and expert placement could stay warm between requests.

- Generation divides the sum of `generated - 1` by the sum of `(generated - 1) / decode_tok_s`. Mean request time averages `done_ms` from request submission to completion, including prompt processing and excluding model loading.
- The score counts `recovered`, which accepts a correct final answer extracted from a last line or Markdown block. The stricter `correct` field also requires the expected format. Truncated answers receive no credit.
- MICRO changed every output sequence in both full versus B40 comparisons. On the 5090, mean output length rose from 661 to 954 tokens. Higher throughput translated into 9.3% less time per request on average. Equal scores on one small set do not establish equal quality.
- The cache experiment used a separate B40 baseline. Both modes updated the cache after prefill. Only the second refreshed it during verification. All 32 output hashes matched across that pair.

## Long context

[Worker results](context.csv) from commit `06df01ef3` on Ubuntu 24.04.3, CUDA 13.0.2, H100 NVL (95,830 MiB), EPYC 9V84 and a 302 GiB container RAM limit. This was an SM90 source build. The packaged Linux archive targets SM75, SM86, SM89 and SM120.

Both runs used [the pinned weights](../../ds41-r2-weights.json), DSpark, MICRO B40 and dynamic expert caching. The worker read a synthetic weather log, then returned the exact passphrase hidden near the beginning. Each row is the first request to a fresh process, with real weights, temperature zero and no reused prompt tokens.

| Worker options | Allocated positions | Input tokens read | Phrase offset | Prefill | Time to first token | DSpark accepted / offered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--auto` | 1,048,576 | 17,437 | 1,964 | 97.50 tok/s | 178.85 s | 6 / 14 |
| `--auto --max-context 32768` | 32,768 | 32,728 | 3,658 | 96.12 tok/s | 340.51 s | 7 / 8 |

The second request used the full budget of 32,728 input tokens, 32 requested output tokens and eight reserved positions. The worker reported `pressure` and skipped the checkpoint. A later turn may need to read the prompt again. Neither a follow-up nor a million-token prompt was measured. These two retrieval checks do not measure generation throughput or general accuracy.

Windows checks on an RTX 4070 Laptop used real GGUF headers and zero-filled tensors for short requests. Long prompts with real weights remain untested on Windows. The r21 long-context checks covered B40 only. The DeepSeek 1214 profile requires CUDA.
