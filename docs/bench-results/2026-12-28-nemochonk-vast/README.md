# NemoChonk Nano 95B A7B Preview on Vast.ai (28 December 2026)

**[8, 12 and 16 GB results](low-vram/README.md)** compare PolyStrata, Strata and
llama.cpp on the RTX 3070, 3060 and 4070 Ti SUPER.
The **[24–48 GB results](iteration-2/README.md)** compare the same second-round
source snapshot on four larger GPUs with the first round, Strata and llama.cpp.
The **[RTX 5090 generation speeds](magnitude-5090/README.md)** put atomic-engine, Strata, Magnitude and llama.cpp side by side.
The tables below preserve the first round and the original benchmarks.

## Combined CUDA results on four GPUs

The combined build generated tokens faster than PolyStrata `7927c244` in all eight
GPU and model pairs at both lengths. After a 4096-token prompt, generation improved
by 28–45% on IQ2_M and 14–96% on MXFP4_MOE. On the 3090, IQ2_M prompt processing at
512 tokens fell from 311 to 298 tokens/s. On the 5090 it fell from 1634 to 1612 for MXFP4_MOE.
Small changes are uncertain with three prompts.

Each value is the median of three different requests. **TTFT** is time to first token
in milliseconds (lower is better). **pp** is prompt processing and **tg** is generation
after the first token, both in tokens per second (higher is better). Click an engine
name for the raw requests. Original and Combined use the same physical host in each group.
All 6,272 PolyStrata output IDs matched between these builds, including the warmups.
This checks greedy output on these prompts only. It does not establish identical logits
or answer quality. We did not test draft decoding.

### IQ2_M

| RTX | Engine | 512 TTFT | 512 pp | 512 tg | 4096 TTFT | 4096 pp | 4096 tg |
|:---|:---|---:|---:|---:|---:|---:|---:|
| 3090 24 GB | [Original](combined/3090/iq/original.jsonl) | 1648.38 | 310.64 | 66.65 | 13859.98 | 295.53 | 52.06 |
| 3090 24 GB | [Combined](combined/3090/iq/combined.jsonl) | 1715.98 | 298.40 | 73.15 | 12935.08 | 316.67 | 66.86 |
| 3090 24 GB | [llama.cpp](combined/3090/iq/llama.jsonl) | 772.09 | 664.32 | 57.56 | 5157.43 | 794.68 | 56.68 |
| 4090 24 GB | [Original](g409024/poly.jsonl) | 1548.03 | 330.79 | 76.27 | 11663.95 | 351.18 | 59.53 |
| 4090 24 GB | [Combined](combined/4090-24/iq/combined.jsonl) | 1309.89 | 390.93 | 86.73 | 9583.56 | 427.41 | 79.58 |
| 4090 24 GB | [llama.cpp](g409024/llama.jsonl) | 874.05 | 586.41 | 48.32 | 6096.47 | 672.07 | 46.47 |
| 4090 48 GB | [Original](g4090/poly.jsonl) | 533.13 | 960.78 | 111.42 | 4501.52 | 910.00 | 85.48 |
| 4090 48 GB | [Combined](combined/4090-48/iq/combined.jsonl) | 390.90 | 1310.47 | 128.30 | 3191.16 | 1283.77 | 120.22 |
| 4090 48 GB | [llama.cpp](g4090/llama.jsonl) | 195.79 | 2635.82 | 122.00 | 1336.46 | 3072.10 | 117.64 |
| 5090 32 GB | [Original](combined/5090/iq/original.jsonl) | 535.24 | 956.83 | 132.04 | 3914.62 | 1046.45 | 102.90 |
| 5090 32 GB | [Combined](combined/5090/iq/combined.jsonl) | 460.23 | 1113.04 | 165.86 | 3707.01 | 1105.12 | 148.75 |
| 5090 32 GB | [llama.cpp](combined/5090/iq/llama.jsonl) | 239.20 | 2156.77 | 126.14 | 1387.13 | 2959.34 | 132.76 |

The tested Strata build rejected this file on the PRO 6000 S. We did not repeat the failure.
The wide Q8_0 prefill kernel ran on the 4090s. The 3090 and 5090 kept the previous
dense prefill kernel. All four used the new attention, grouped Q8_0 decode projections
and normalization. Normalization keeps twelve values per thread in registers across the sum.
An [intermediate build](combined/4090-48/iq/norm.jsonl) with those four changes reached
120.25 tokens/s at 4096 on the 48 GB 4090.

### MXFP4_MOE

| RTX | Engine | 512 TTFT | 512 pp | 512 tg | 4096 TTFT | 4096 pp | 4096 tg |
|:---|:---|---:|---:|---:|---:|---:|---:|
| 3090 24 GB | [Original](combined/3090/mx/original.jsonl) | 3880.92 | 131.93 | 48.01 | 29271.28 | 139.93 | 39.58 |
| 3090 24 GB | [Combined](combined/3090/mx/combined.jsonl) | 1510.20 | 339.05 | 82.44 | 9747.06 | 420.24 | 77.48 |
| 3090 24 GB | [Strata](combined/3090/mx/strata.jsonl) | 831.02 | 620.79 | 69.29 | 4281.71 | 958.18 | 59.47 |
| 3090 24 GB | [llama.cpp](combined/3090/mx/llama.jsonl) | 1947.09 | 263.11 | 39.10 | 12839.84 | 319.06 | 39.17 |
| 4090 24 GB | [Original](g409024/mx/poly.jsonl) | 4087.95 | 125.25 | 44.27 | 30362.23 | 134.91 | 40.17 |
| 4090 24 GB | [Combined](combined/4090-24/mx/combined.jsonl) | 1769.15 | 289.43 | 81.00 | 4422.17 | 926.30 | 74.03 |
| 4090 24 GB | [Strata](g409024/mx/strata.jsonl) | 791.49 | 651.57 | 83.14 | 3965.02 | 1034.73 | 72.88 |
| 4090 24 GB | [llama.cpp](g409024/mx/llama.jsonl) | 1955.05 | 261.96 | 31.94 | 13600.07 | 301.20 | 31.77 |
| 4090 48 GB | [Original](g4090/mx/poly.jsonl) | 195.13 | 2628.34 | 98.61 | 1156.98 | 3541.11 | 77.24 |
| 4090 48 GB | [Combined](combined/4090-48/mx/combined.jsonl) | 195.31 | 2624.30 | 112.08 | 1009.82 | 4057.45 | 104.85 |
| 4090 48 GB | [Strata](g4090/mx/strata.jsonl) | 912.94 | 563.57 | 55.69 | 4705.47 | 871.44 | 81.89 |
| 4090 48 GB | [llama.cpp](g4090/mx/llama.jsonl) | 337.85 | 1522.98 | 56.17 | 2067.88 | 1983.39 | 60.63 |
| 5090 32 GB | [Original](combined/5090/mx/original.jsonl) | 313.44 | 1634.22 | 75.78 | 1319.36 | 3105.38 | 69.64 |
| 5090 32 GB | [Combined](combined/5090/mx/combined.jsonl) | 317.76 | 1612.09 | 81.89 | 1219.86 | 3362.06 | 79.39 |
| 5090 32 GB | [Strata](combined/5090/mx/strata.jsonl) | 445.71 | 1159.18 | 135.50 | 1469.94 | 2795.39 | 122.28 |
| 5090 32 GB | [llama.cpp](combined/5090/mx/llama.jsonl) | 845.68 | 606.12 | 79.66 | 5090.94 | 804.96 | 77.48 |

The combined run set `POLY_NANO_MX_STREAM=1` for MXFP4_MOE only.
On both 24 GB cards the experts exceeded the pinned-memory budget. Auto chose
4096-token batches and cached part of each expert bank. This mapped 45,696 MiB on
the host. The 5090 and 48 GB 4090 kept the existing MX prefill path with 2048-token
batches. See the `combined.stderr` files beside the data for placement.

On the 24 GB 4090, a separate [trace summary](combined/4090-24/mx/baseline_profile.txt)
of the original cold 512-token prompt recorded 5,482 host-to-device transfers of at
least 1 MiB, totaling 24.67 GiB. The new path groups rows by expert, starts transfers
during attention and brings frequently used CPU experts into the GPU cache.
The [streaming prototype alone](combined/4090-24/mx/stream-only.jsonl) reached
887.33 pp and 62.94 tg at 4096. In the combined run, the first 128-token warmup
on that host took 2.61 seconds to first token, up from 2.38. Warmup is excluded from medians.

### Hosts, thread counts and reproduction

The 4090s use the original host and competitor runs below. The other two machines
were new rentals. We measured all engines again there, using the same prompts.
Each engine ran alone on the GPU. CPU quotas and clocks were not under our control.
The original IQ2_M measurement on the new 5090 overlapped a model download.

| Host | CPU | Power limit | PolyStrata CPU experts (IQ2 / MX) | Strata CPU (MX) | llama.cpp CPU |
| --- | --- | ---: | ---: | ---: | ---: |
| [3090 24 GB](combined/3090/hw) | Threadripper PRO 5955WX | 300 W | 10 / 10 | 10 | 10 |
| [4090 24 GB](g409024/hw) | Core i9-12900K | 450 W | 15 / 15 | 21 | 8 |
| [4090 48 GB](g4090/hw) | AMD engineering sample | 450 W | all on GPU / 16 | 125 | 64 |
| [5090 32 GB](combined/5090/hw) | EPYC 9354 | 575 W | 15 / 15 | 15 | 15 |

Use the [build and request procedure](#reproduce) below. Combined used the
first-round Nano sources identified by the digests below. Use a fresh output directory per run.
Run `python3 -u bench.py poly` for IQ2_M and
`POLY_NANO_MX_STREAM=1 python3 -u ../mxbench.py poly` from the MX directory.
For the new 3090 and 5090, append `--cpu-threads N` to Strata and `-t N -tb N` to
llama.cpp in the scripts. Set N to 10 and 15 respectively. The [first IQ2_M llama.cpp
run on the 5090](combined/5090/iq/default-llama.jsonl) used 64 threads with a quota of
15.36 CPU cores. We observed CPU throttling and a median of 13.37 tg at 4096.
We show the run within the CPU quota in the table.

The timed build used these SHA-256 digests in `engine/src/poly/`.

```text
cb6e6292060baa9c3e7ff8dd6550d3360522be50d3fb8be315df589cd9576615  nemochonk.cu
74b583aa81df5611810006545cfeda104b1635d6d4f7fe40717986e11a16494d  nemochonk_auto.hpp
09ed90ed8f55de5b31b4568b2e4b3a30fcdc89928fad0a325830eeb42210d77b  nemochonk_cpu.cuh
7c0bd28f34ff7b7d64a8dbcc2032f2331774674dc7456786857ae7cf85242695  nemochonk_mx.cuh
```

After timing, the prefill loop was changed to advance by the number of tokens
actually processed in the last batch. This avoids a possible signed overflow near
the context limit when a 4096-token batch is only partly filled. We checked a
4097-token input and eight output tokens on the 24 GB 4090 with MXFP4_MOE.
The input hash and all eight IDs matched ([original](combined/4090-24/mx/original4097.jsonl),
[final](combined/4090-24/mx/tail4097.jsonl)). To reproduce that check, use
`[4097]` for the prompt list and `count=8` in mxbench.py. We did not test
a context near the integer limit or retime the full comparison after this change.

## Original five-host comparison

These figures precede the CUDA changes. The 3090 and 5090 here had different CPUs
and power limits from the ones in the combined run. The PRO 6000 S was released
before the optimization work.

## IQ2_M before optimization

| RTX | Engine | 512 TTFT | 512 pp | 512 tg | 4096 TTFT | 4096 pp | 4096 tg |
|:---|:---|---:|---:|---:|---:|---:|---:|
| 3090 24 GB | [PolyStrata](g3090/poly.jsonl) | 1914.69 | 267.45 | 60.82 | 13215.53 | 309.95 | 47.36 |
| 3090 24 GB | [llama.cpp](g3090/llama.jsonl) | 772.37 | 664.58 | 24.86 | 4724.04 | 867.63 | 24.92 |
| 4090 24 GB | [PolyStrata](g409024/poly.jsonl) | 1548.03 | 330.79 | 76.27 | 11663.95 | 351.18 | 59.53 |
| 4090 24 GB | [llama.cpp](g409024/llama.jsonl) | 874.05 | 586.41 | 48.32 | 6096.47 | 672.07 | 46.47 |
| 4090 48 GB | [PolyStrata](g4090/poly.jsonl) | 533.13 | 960.78 | 111.42 | 4501.52 | 910.00 | 85.48 |
| 4090 48 GB | [llama.cpp](g4090/llama.jsonl) | 195.79 | 2635.82 | 122.00 | 1336.46 | 3072.10 | 117.64 |
| 5090 32 GB | [PolyStrata](g5090/poly.jsonl) | 483.80 | 1058.51 | 144.65 | 3956.32 | 1035.44 | 107.88 |
| 5090 32 GB | [llama.cpp](g5090/llama.jsonl) | 290.18 | 2018.10 | 53.42 | 1538.76 | 2665.87 | 53.53 |
| PRO 6000 S 96 GB | [PolyStrata](g6000/poly.jsonl) | 480.36 | 1066.00 | 142.23 | 4009.04 | 1021.73 | 103.38 |
| PRO 6000 S 96 GB | [llama.cpp](g6000/llama.jsonl) | 129.65 | 3975.16 | 156.94 | 867.42 | 4731.13 | 149.65 |

Strata [failed to load IQ2_M](g6000/strata.stderr) on the PRO 6000 S with
`unsupported GGUF expert quant pair (UNKNOWN, UNKNOWN) in blk.3`. We skipped it on the other cards.
The PRO 6000 S row for llama.cpp uses the complete CUDA0 rerun. We discarded an incomplete CPU fallback.

## MXFP4_MOE before optimization

| RTX | Engine | 512 TTFT | 512 pp | 512 tg | 4096 TTFT | 4096 pp | 4096 tg |
|:---|:---|---:|---:|---:|---:|---:|---:|
| 4090 24 GB | [PolyStrata](g409024/mx/poly.jsonl) | 4087.95 | 125.25 | 44.27 | 30362.23 | 134.91 | 40.17 |
| 4090 24 GB | [Strata](g409024/mx/strata.jsonl) | 791.49 | 651.57 | 83.14 | 3965.02 | 1034.73 | 72.88 |
| 4090 24 GB | [llama.cpp](g409024/mx/llama.jsonl) | 1955.05 | 261.96 | 31.94 | 13600.07 | 301.20 | 31.77 |
| 4090 48 GB | [PolyStrata](g4090/mx/poly.jsonl) | 195.13 | 2628.34 | 98.61 | 1156.98 | 3541.11 | 77.24 |
| 4090 48 GB | [Strata](g4090/mx/strata.jsonl) | 912.94 | 563.57 | 55.69 | 4705.47 | 871.44 | 81.89 |
| 4090 48 GB | [llama.cpp](g4090/mx/llama.jsonl) | 337.85 | 1522.98 | 56.17 | 2067.88 | 1983.39 | 60.63 |
| PRO 6000 S 96 GB | [PolyStrata](g6000/mx/poly.jsonl) | 114.12 | 4487.29 | 138.86 | 976.86 | 4193.71 | 101.09 |
| PRO 6000 S 96 GB | [Strata](g6000/mx/strata.jsonl) | 115.31 | 4561.25 | 171.18 | 634.84 | 6490.56 | 160.21 |
| PRO 6000 S 96 GB | [llama.cpp](g6000/mx/llama.jsonl) | 127.29 | 4049.70 | 158.73 | 839.80 | 4888.32 | 151.30 |

The initial 3090 and 5090 rentals ended before the MXFP4_MOE runs. See the combined results above for the second rentals.

## CUDA attention change on the 48 GB RTX 4090

This follow-up used IQ2_M on the same host with the same prompts and no draft.
The [original build](g4090/poly.jsonl) used commit `7927c244`. The [second build](g4090/attention/poly.jsonl)
changed only Nano attention. It scored keys in parallel, loaded values in tiles of 64 and kept
the original order of floating-point sums. It also shared keys across four heads during prefill.

| Input tokens | Original pp | New pp | Original tg | New tg | Change in tg |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 960.78 | 966.22 | 111.42 | 116.88 | +4.9% |
| 4096 | 910.00 | 947.01 | 85.48 | 109.80 | +28.5% |

All 784 generated IDs matched, including warmup. A separate 2046-token prompt crossed the
2048-position boundary where Nano starts selecting keys. All eight IDs matched
([before](g4090/attention/base-boundary.jsonl), [after](g4090/attention/new-boundary.jsonl)).
An [isolated kernel comparison](g4090/attention/parity.txt) found the same bits in 503,808 FP32 outputs.
These checks did not cover a full speculative decoding run.

In a separate CUPTI trace of 16 decode steps, the attention kernels took 7.170 ms before and
1.163 ms after at 512 tokens. At 4096 tokens they took 44.624 ms before and 3.289 ms after.
These times include scoring and combining values, excluding index selection and all other model work.

## Choosing the IQ2_M prefill kernel

We used a [second RTX 4090 48 GB host](gprefill/hw) with an EPYC 7B13 to isolate the
dense Q8_0 projections. This time we requested 16 output tokens in every case,
including warmup. All four builds used the same input IDs as the original run.

| Build | 512 pp | 4096 pp | Output IDs on six measured requests |
| --- | ---: | ---: | --- |
| [Original](gprefill/base.jsonl) | 940.14 | 891.69 | Reference |
| [Wide MMA alone](gprefill/wide.jsonl) | 1267.64 | 1187.25 | 96 of 96 matched |
| [GEMM experiment](gprefill/gemm.jsonl) | 1657.49 | 1545.89 | 86 of 96 matched |
| [Wide MMA and attention](gprefill/combined.jsonl) | 1279.36 | 1255.09 | 96 of 96 matched |

The wide kernel processes a 256-token batch in one launch instead of 32 groups of eight.
It preserves the original reduction order. The GEMM experiment changed that order and
first diverged at output token seven on case 5. We left that experiment out of the change.

## Combining attention, wide prefill and grouped Q8_0 projections

Back on the original 48 GB RTX 4090, we grouped the projections that read the same input
during generation. With [attention and grouped projections](g4090/q8decode/poly.jsonl),
generation reached 122.23 and 114.81 tokens/s at 512 and 4096 input tokens.
The following [combined run](g4090/integrated/poly.jsonl) also used wide prefill.
Both runs matched the original 784 output IDs, including warmup.

| Input | TTFT before / after (ms) | pp before / after | tg before / after | llama.cpp tg |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 533.13 / 392.97 | 960.78 / 1303.79 | 111.42 / 122.14 | 122.00 |
| 4096 | 4501.52 / 3197.04 | 910.00 / 1281.36 | 85.48 / 114.83 | 117.64 |

The combined run used the same command and 128-token responses as the original run.
The SHA-256 of `engine/src/poly/nemochonk.cu` for that build was
`1b8af20334ad8ea0dc7d62ac111e082e9d78267f2aed160d16a99ad64a753540`.

## Hosts and limits

One GPU per host. The links give driver, VRAM, power limit, maximum PCIe link, CPU and NUMA details.
The last two lines of each `hw` file are the cgroup CPU quota and period in microseconds, then the RAM limit in bytes.

| RTX | CPU | Power limit | PolyStrata CPU experts (IQ2 / MX) | Strata CPU (MX) | llama.cpp CPU |
|:---|:---|---:|---:|---:|---:|
| [3090 24 GB](g3090/hw) | EPYC 7713 | 280 W | 16 / – | – | 128 |
| [4090 24 GB](g409024/hw) | Core i9-12900K | 450 W | 15 / 15 | 21 | 8 |
| [4090 48 GB](g4090/hw) | AMD engineering sample | 450 W | all on GPU / 16 | 125 | 64 |
| [5090 32 GB](g5090/hw) | EPYC 75F3 | 450 W | 15 / – | – | 32 |
| [PRO 6000 S 96 GB](g6000/hw) | Threadripper PRO 9985WX | 600 W | all on GPU / all on GPU | 125 | 64 |

Engines chose their own CPU thread counts and weight placement. The counts above come from startup logs.
A dash means no run. CPU quotas differ, and network transfers may have overlapped some IQ2_M requests.
Compare engines on the same host and file. With three samples per length, small gaps are uncertain.
We measured speed only. Generated token IDs can differ.

## Requests and timing

In the original comparison, each engine stayed up for seven requests at temperature 0 with an 8192-token context. The tokenizer used low reasoning
effort and synthetic visitor logs. Case 0 (128 in, 16 out) warmed the engine and stays in the files only.
Cases 1–3 used 512 input tokens and cases 4–6 used 4096. All 114 measured requests produced 128 tokens.
For each case, `SHA-256(str(ids).encode())` matched across all 19 files, including both quantizations.

PolyStrata used `--auto --no-draft --answer-reserve 0`, Strata used `--mtp 0 --lookup 0 --expert-profile off`
and llama.cpp used `-np 1 --device CUDA0 --fit on -lv 4 --cache-ram 0 --no-warmup`.
TTFT starts when the client sends the request and ends at the first streamed token. PolyStrata and Strata
used `GEN` over standard input and output. llama.cpp used local HTTP `/completion` with `cache_prompt=false`
and seed 42. For each measured row, pp = input tokens / prompt seconds and tg = 127 / generation seconds,
using engine timings from `DONE` or `timings`. Take the median of `ttft_ms`, `pp_tps` and `tg_tps`
separately for each length. The tables omit the client-side `wall_tps`.

## Reproduce

Use a fresh directory on Ubuntu 24.04 with CUDA 13.0.2 devel, CMake, Ninja, Python 3, `python3-regex`
and `libgomp1`. Copy [bench.py](bench.py) and [mxbench.py](mxbench.py) there. They include the exact
prompts, server commands and timing code. Each script appends to its JSONL files.

- Put PolyStrata `7927c244c094e8220600f78cf256d6c2123bd852` in `poly/`.
- Put the `engine/` directory from [Strata 464a7bde](https://github.com/Niko1221/Strata/tree/464a7bde8c67caf98a65a971fa8bc9856720941c) at the working directory root.
- Extract [llama.cpp b13747 for CUDA 13.5](https://github.com/ggml-org/llama.cpp/releases/download/b13747/llama-b13747-bin-ubuntu-cuda-13.5-x64.tar.gz)
  (`6a1e889f728c662bff50916d71152465b059c69f`) into `llama/` with `--strip-components=1`.
  Put `libcudart.so.13` from `nvidia-cuda-runtime` 13.5.76 beside `llama-server`.
- From [AtomicChat GGUF revision bdfb367d](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/tree/bdfb367d5cc359c787bd7a92492c6751d737915c),
  save `NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf` as `model.gguf`. Put both MXFP4_MOE shards
  in `mx/` under their original names. Keep each license with its weights.

```sh
set -e
sha256sum -c - <<'SHA'
c2dd934ffc6a39a110ba631eacce42eba028d86d7238b731d33153f4380ebd02  model.gguf
49135fb4e723d9f8756642bb64b0b9b3aa467a59a3498468509f462d72ab34ed  mx/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf
d8b7bbf6b827438a287b2e8472941ebcc6c9eecf4861cc7115ca918d96e90bd7  mx/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00002-of-00002.gguf
SHA

arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
cmake -S poly/engine -B bp -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$arch-real" -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_BUILD_POLY=ON -DSTRATA_POLY_NEMOCHONK=ON -DSTRATA_BUILD_TESTS=OFF
cmake --build bp --target strata-poly -j10
cmake -S engine/src/nemochonk -B bu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$arch"
cmake --build bu --target strata-nemochonk -j6

python3 -u bench.py poly llama
cd mx
ln -s ../bp ../bu ../llama ../poly .
python3 -u ../mxbench.py strata poly llama
```
