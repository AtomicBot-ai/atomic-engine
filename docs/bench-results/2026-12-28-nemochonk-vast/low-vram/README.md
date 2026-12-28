# NemoChonk Nano 95B A7B Preview on 8, 12 and 16 GB cards

These runs use the [second CUDA round](../iteration-2/README.md) on three more
Vast.ai hosts on 28 December 2026. Each engine ran alone on each GPU.
We set the CPU thread count of each competitor to the number Auto selected
for PolyStrata. All runs used the same input token IDs for each test case.
Strata 464a7bde [rejected IQ2_M](../g6000/strata.stderr) on the original 96 GB host.
We skipped that combination here. The llama.cpp build was b13747 with CUDA.

| RTX | CPU | Power | Threads per engine |
|:---|:---|---:|---:|
| [3070 8 GB](8gb/hw) | EPYC 7D12 | 175 W | 16 |
| [3060 12 GB](12gb/hw) | Xeon E5-2683 v4 | 135 W | 16 |
| [4070 Ti SUPER 16 GB](16gb/hw) | Threadripper PRO 5945WX | 265 W | 11 |

After a 128-token warmup with a 16-token answer, each engine handled three
different prompts of each length and returned 128 tokens per prompt. The
tables give independent medians. **pp** and **tg** are input and generation
rates in tokens/s from engine timings. Generation counts the 127 tokens after
the first. **TTFT** is client time to the first token in milliseconds.
**Total** is client time to the last token in seconds. It includes the time
to the first token. We used local HTTP for llama.cpp and pipes for the other engines.
All 4,704 PolyStrata output IDs, including warmups, matched the corresponding
second-round runs on the 24 GB 4090. This checks greedy decoding on these
prompts only. These small samples do not establish a stable ranking for close results.

## 4096 input tokens

| RTX | Quant | Engine | pp | tg | TTFT (ms) | Total (s) |
|:---|:---|:---|---:|---:|---:|---:|
| 3070 8 GB | IQ2_M | [PolyStrata](8gb/iq/poly.jsonl) | 645.25 | 30.56 | 6348.30 | 10.504 |
| 3070 8 GB | IQ2_M | [llama.cpp](8gb/iq/llama.jsonl) | 322.64 | 29.49 | 12699.12 | 17.004 |
| 3070 8 GB | MXFP4_MOE | [PolyStrata](8gb/mx/poly.jsonl) | 299.55 | 36.27 | 13674.10 | 17.166 |
| 3070 8 GB | MXFP4_MOE | [Strata](8gb/mx/strata.jsonl) | 181.70 | 28.73 | 22552.53 | 26.890 |
| 3070 8 GB | MXFP4_MOE | [llama.cpp](8gb/mx/llama.jsonl) | 183.03 | 23.16 | 22382.49 | 27.865 |
| 3060 12 GB | IQ2_M | [PolyStrata](12gb/iq/poly.jsonl) | 471.05 | 29.40 | 8695.92 | 13.015 |
| 3060 12 GB | IQ2_M | [llama.cpp](12gb/iq/llama.jsonl) | 240.99 | 21.92 | 17002.42 | 22.778 |
| 3060 12 GB | MXFP4_MOE | [PolyStrata](12gb/mx/poly.jsonl) | 223.08 | 33.65 | 18361.34 | 22.177 |
| 3060 12 GB | MXFP4_MOE | [Strata](12gb/mx/strata.jsonl) | 188.73 | 20.62 | 21721.51 | 27.619 |
| 3060 12 GB | MXFP4_MOE | [llama.cpp](12gb/mx/llama.jsonl) | 115.51 | 19.82 | 35463.60 | 41.869 |
| 4070 Ti SUPER 16 GB | IQ2_M | [PolyStrata](16gb/iq/poly.jsonl) | 1657.90 | 67.88 | 2470.82 | 4.340 |
| 4070 Ti SUPER 16 GB | IQ2_M | [llama.cpp](16gb/iq/llama.jsonl) | 787.10 | 49.50 | 5205.73 | 7.783 |
| 4070 Ti SUPER 16 GB | MXFP4_MOE | [PolyStrata](16gb/mx/poly.jsonl) | 744.05 | 72.68 | 5505.19 | 7.252 |
| 4070 Ti SUPER 16 GB | MXFP4_MOE | [Strata](16gb/mx/strata.jsonl) | 626.95 | 55.38 | 6538.69 | 8.811 |
| 4070 Ti SUPER 16 GB | MXFP4_MOE | [llama.cpp](16gb/mx/llama.jsonl) | 411.20 | 44.18 | 9962.87 | 12.837 |

## 512 input tokens

| RTX | Quant | Engine | pp | tg | TTFT (ms) | Total (s) |
|:---|:---|:---|---:|---:|---:|---:|
| 3070 8 GB | IQ2_M | [PolyStrata](8gb/iq/poly.jsonl) | 349.63 | 32.14 | 1464.63 | 5.407 |
| 3070 8 GB | IQ2_M | [llama.cpp](8gb/iq/llama.jsonl) | 264.56 | 29.12 | 1937.36 | 6.297 |
| 3070 8 GB | MXFP4_MOE | [PolyStrata](8gb/mx/poly.jsonl) | 174.83 | 36.64 | 2928.89 | 6.395 |
| 3070 8 GB | MXFP4_MOE | [Strata](8gb/mx/strata.jsonl) | 170.11 | 29.85 | 3018.74 | 7.273 |
| 3070 8 GB | MXFP4_MOE | [llama.cpp](8gb/mx/llama.jsonl) | 155.63 | 24.57 | 3291.57 | 8.461 |
| 3060 12 GB | IQ2_M | [PolyStrata](12gb/iq/poly.jsonl) | 295.37 | 32.64 | 1733.66 | 5.619 |
| 3060 12 GB | IQ2_M | [llama.cpp](12gb/iq/llama.jsonl) | 205.04 | 22.08 | 2499.29 | 8.236 |
| 3060 12 GB | MXFP4_MOE | [PolyStrata](12gb/mx/poly.jsonl) | 123.97 | 34.16 | 4130.39 | 7.848 |
| 3060 12 GB | MXFP4_MOE | [Strata](12gb/mx/strata.jsonl) | 127.03 | 22.26 | 4043.62 | 9.807 |
| 3060 12 GB | MXFP4_MOE | [llama.cpp](12gb/mx/llama.jsonl) | 99.20 | 19.75 | 5163.60 | 11.532 |
| 4070 Ti SUPER 16 GB | IQ2_M | [PolyStrata](16gb/iq/poly.jsonl) | 1195.70 | 76.14 | 428.26 | 2.096 |
| 4070 Ti SUPER 16 GB | IQ2_M | [llama.cpp](16gb/iq/llama.jsonl) | 674.55 | 49.31 | 759.83 | 3.335 |
| 4070 Ti SUPER 16 GB | MXFP4_MOE | [PolyStrata](16gb/mx/poly.jsonl) | 416.46 | 74.94 | 1229.48 | 2.924 |
| 4070 Ti SUPER 16 GB | MXFP4_MOE | [Strata](16gb/mx/strata.jsonl) | 337.75 | 58.56 | 1520.92 | 3.583 |
| 4070 Ti SUPER 16 GB | MXFP4_MOE | [llama.cpp](16gb/mx/llama.jsonl) | 276.51 | 42.09 | 1852.44 | 4.815 |

## Reproduce

Use the [original build instructions and GGUF files](../README.md#reproduce) with
the [second-round PolyStrata sources and options](../iteration-2/README.md#reproduce).
Copy [bench.py](../bench.py) and [mxbench.py](../mxbench.py) into the working
directory. In both scripts, add the following immediately before the line
that prints the command in the run function. Set NC_THREADS to the value in
the hardware table. The raw result files include the warmup as case 0.

```python
    n = os.environ["NC_THREADS"]
    if llama:
        args.extend(["-t", n, "-tb", n])
    if engine == "strata":
        args.extend(["--cpu-threads", n])
```

Run in fresh output directories. The example uses the 3070. The 3060 also
used 16 threads and the 4070 Ti SUPER used 11.

```sh
export NC_THREADS=16
POLY_NANO_IQ_PREFILL=1 POLY_NANO_IQ_STREAM=1 python3 -u bench.py poly
python3 -u bench.py llama
cd mx
ln -s ../bp ../bu ../llama ../poly .
POLY_NANO_MX_STREAM=1 python3 -u ../mxbench.py poly
python3 -u ../mxbench.py strata llama
```

For each measured request, compute total seconds as
`ttft_ms / 1000 + (generated - 1) / wall_tps` before taking the median.
The engine logs and selected llama.cpp startup lines accompany each JSONL file.
