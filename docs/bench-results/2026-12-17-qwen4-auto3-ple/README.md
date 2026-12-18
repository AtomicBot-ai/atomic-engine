# Qwen4 Auto 3 on CUDA with 16 and 32 GiB host memory budgets

On 17 December 2026 three Linux workers completed all 54 requests. Auto 3 chose a bounded direct reader for every 16 GiB run and background warming of a mapped table for every 32 GiB run. Both paths used the same Q8_0 embedding table. No PLE flag was set.

**The budgets apply to the worker.** The hosts had more physical memory. Their read-only cgroup mounts prevented a hard limit on the combined memory of the process and the OS file cache. See [how the limits were applied](#memory-limits) before using these figures for capacity planning.

## Decode speed

Each input column shows tokens per second over three requests. The mixed column combines all nine requests. Peak RSS includes file-backed pages resident in the process. It excludes other pages held in the OS file cache.

| GPU | Budget | PLE | Python | Event log | Manual | Mixed | Peak RSS |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 3090 | 16 GiB | direct | 319.13 | 212.99 | 172.09 | **219.95** | 2.13 GiB |
| RTX 3090 | 32 GiB | mmap | 331.26 | 218.29 | 178.28 | **227.12** | 9.24 GiB |
| RTX 4060 Ti | 16 GiB | direct | 223.60 | 130.98 | 97.35 | **134.05** | 1.68 GiB |
| RTX 4060 Ti | 32 GiB | mmap | 225.99 | 132.10 | 97.27 | **134.68** | 17.96 GiB |
| RTX 4070 | 16 GiB | direct | 185.34 | 171.74 | 114.16 | **150.16** | 6.26 GiB |
| RTX 4070 | 32 GiB | mmap | 187.63 | 160.22 | 105.81 | **142.71** | 7.18 GiB |

Only the 3090 on Python exceeded 300 tokens/s. Its range across the six Python runs was 317.76–331.55 tokens/s. The 4070 placed 7,040 of 10,496 routed experts in VRAM at load. The other GPUs placed all 10,496. Each tier learned its own timings and adapted the verification window. The differences between rows include calibration, scheduling and sometimes different continuations. They do not measure an isolated speedup from one reader.

| GPU | CPU | Workers | Prompt tok/s, 16 → 32 GiB | Prompt + decode seconds | Process seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 3090 24 GB | Ryzen 9 7950X | 30 | 4035 → 4238 | 2.612 → 2.496 | 5.414 → 5.396 |
| RTX 4060 Ti 16 GB | Ryzen 9 5950X | 15 | 2363 → 2418 | 4.422 → 4.338 | 7.917 → 8.063 |
| RTX 4070 12 GB | Ryzen 9 3950X | 15 | 2891 → 2820 | 3.686 → 3.802 | 17.402 → 17.754 |

## Memory limits

- Each worker ran with Linux `RLIMIT_DATA` set to 16 or 32 GiB. A watchdog sampled `/proc/PID/status` every 25 ms and would terminate a worker over the RSS budget. Peak RSS takes the maximum of the sampled RSS, sampled high water mark and the kernel's `wait4` high water mark. No worker exceeded its budget, triggered the guard or showed sampled swap usage.
- The benchmark build redirected the two host memory probes to a private view of `memory.max` containing the tier in bytes. The view linked `memory.current`, `memory.stat` and `memory.high` to the actual cgroup. The engine made all reader decisions. The normal worker uses the system paths.
- The real cgroup limits were about 59–85 GiB. The kernel could retain extra file pages between launches. Cold storage and sustained serving on physically small hosts remain unmeasured.
- The PLE table was 20,752 MiB. The direct reader estimate was 143 MiB. After expert placement the free memory estimates ranged from 10,434 to 15,258 MiB at 16 GiB and 26,819 to 31,642 MiB at 32 GiB. The warm-up needs the table, any pending CPU experts and 4 GiB of reserve. Warming runs concurrently and can end when the process exits.

## Output checks

17 of 27 paired greedy answers matched all 129 token IDs (3090 6/9, 4060 Ti 8/9, 4070 3/9). All ten differing pairs used DFlash2 with the same KV format on both sides and different verification width counts. Their common prefixes ranged from 8 to 122 tokens. This association does not establish a cause.

A separate [diagnostic](row-check.json) repeated the first manual prompt on the 3090 with its saved 16 GiB calibration state from just before that request. It compared each direct row with the corresponding mapped bytes before dequantization. All 134,672 rows matched across 103 batches. That run reproduced the earlier mapped answer. It is excluded from throughput figures. Greedy equivalence across configurations and model quality remain unproven.

## Method and data

The model was [GSQ-RCO IQ3_XXS with Q8_0 PLE](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/5ad37d0645bfce69cab202c1077fad1243e25bed). The Q8_0 file served as the second GGUF shard. All hosts used the same expert profile, draft and three token files as the [previous Auto 3 measurements](../2026-12-17-qwen4-auto3/). Each process saw one prompt. The command for both budgets was identical apart from the timing directory and input path.

```sh
STRATA_POLY_TOKEN_TIMES=1 "$worker" --model "$first_shard" --spec-auto \
  --qwen4-dflash2 "$draft" --spec-auto-dir "$timings" --max-context 8448 \
  --tokens "@$input" --max-new 129 --temperature 0 \
  --prompt-cache 0 --conversation-cache-mib 0
```

- Each GPU and budget started with an empty timing directory. The next eight processes reused that history. The input order was Python, log, manual / log, manual, Python / manual, Python, log. The order of the two budgets alternated on each prompt. The 4070 started with 32 GiB, the other two with 16 GiB.
- Decode uses the worker's 128 timed intervals for 129 output tokens. Rates are harmonic means. Prompt plus decode time averages `8192 / prompt_rate + 128 / decode_rate`. Process time includes startup and teardown.
- [All requests](runs.csv) include prompt and generation rates, reader selection, mode, KV layout, output hashes and matching prefix length against the corresponding 16 GiB request. Window counts list widths 1 through 8 in order. The direct reader's bytes and wait time cover all its reads. The process I/O counter covers the whole worker.
- [Summary](summary.csv) groups results by GPU, budget and prompt. [SHA-256 checksums](checksums.json) identify inputs, weights, shared profile, source overlay and the instrumented workers. Each CUDA build reused existing release objects for the unchanged units from the earlier Auto 3 benchmark.
