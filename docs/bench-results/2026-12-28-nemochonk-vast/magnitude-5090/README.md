# NemoChonk Nano 95B generation speed on the RTX 5090: atomic-engine, Strata, Magnitude and llama.cpp

We ran four engines on the same rented machine with one RTX 5090 32 GB on
28 December 2026. With the 53.4 GB MXFP4_MOE file and a 4,096-token prompt,
atomic-engine generated **135.84 tokens/s**, Strata 122.28, Magnitude 101.48
and llama.cpp 77.48.

This page compares generation speed only: the 127 tokens after the first one.
It does not compare prompt processing, time to first token or total time.
Those timings are in the raw files.

## MXFP4_MOE

Generation speed in tokens/s, higher is better.

| Engine | After 4,096 input tokens | After 512 input tokens |
|:---|---:|---:|
| [atomic-engine](../iteration-2/5090/mx.jsonl) | **135.84** | **144.04** |
| [Strata](../combined/5090/mx/strata.jsonl) | 122.28 | 135.50 |
| [Magnitude](mx.jsonl) | 101.48 | 133.62 |
| [llama.cpp](../combined/5090/mx/llama.jsonl) | 77.48 | 79.66 |

## IQ2_M

The tested Strata build does not load this file.

| Engine | After 4,096 input tokens | After 512 input tokens |
|:---|---:|---:|
| [atomic-engine](../iteration-2/5090/iq.jsonl) | **148.80** | **180.01** |
| [Magnitude](iq.jsonl) | 124.85 | 130.44 |
| [llama.cpp](../combined/5090/iq/llama.jsonl) | 132.76 | 126.14 |

Each number is the median of three different prompts with 128 output tokens.
The rates come from each engine's own timings. Three prompts are not enough to
rank engines when the results are close. All answers stopped at 128 tokens, so
this run says nothing about answer quality.

`python summary.py` prints these numbers from the raw files and checks them
against [results.csv](results.csv).

## Setup

- RTX 5090 32 GB, 575 W, PCIe 5.0 x16, driver 615.71.09
- AMD EPYC 9354 with a CPU quota of 15.36 cores and a RAM limit of 275 GB
- 8,192-token context, temperature 0, speculative decoding off, one request at a time
- One 128-token warmup before the measured requests, not counted here
- The same GGUF files for every engine

| Engine | Version | Settings |
|:---|:---|:---|
| atomic-engine | [second CUDA round](../iteration-2/README.md#reproduce) | `--auto`, which chose 15 CPU threads |
| Strata | [464a7bde](https://github.com/Niko1221/Strata/tree/464a7bde8c67caf98a65a971fa8bc9856720941c) | 15 CPU threads |
| Magnitude | [0.3.56](https://github.com/magnitudedev/magnitude) | automatic placement, no drafter |
| llama.cpp | b13747 | `--fit on`, 15 CPU threads |

atomic-engine ran with `POLY_NANO_MX_STREAM=1` for MXFP4_MOE and with
`POLY_NANO_IQ_STREAM=1 POLY_NANO_IQ_PREFILL=1` for IQ2_M. These experimental
switches are [off by default](../../../NEMOCHONK.md). The second-round
[report](../iteration-2/README.md) calls the engine PolyStrata.

## How Magnitude was measured

Magnitude ran as a local server and got each prompt as text over HTTP. The
other engines got token IDs. In the measured text prompts one space or comma
merges with the newline after it, so Magnitude read 511 and 4,095 tokens. The
rest of the prompt is identical. [raw/inputs.log](raw/inputs.log) shows the difference.

Magnitude keeps its expert cache between requests. Its log shows every expert in
RAM before the first measured request. The first 511-token request of each file
still reported SSD reads. The 4,095-token MXFP4_MOE requests reported none.
Prompt caching was off and the server reported zero cached tokens for every request.

Magnitude ran after the other engines on the same machine. We did not control
the load on the host.

## Files

- [mx.jsonl](mx.jsonl) and [iq.jsonl](iq.jsonl): Magnitude requests with the
  full request body, timings and answers. The first line of each file is the warmup.
- `raw/*-sse.jsonl.gz`: every streamed event with its client time
- `raw/service.log` and `raw/serve.log`: excerpts from the server logs with
  device IDs removed
- `raw/*-state.json` and `raw/*-after.json`: Magnitude's memory placement before
  and after the run
- [Hardware](../combined/5090/hw), [atomic-engine log](../iteration-2/5090/mx.stderr),
  [Strata log](../combined/5090/mx/strata.stderr) and
  [llama.cpp log](../combined/5090/mx/llama.txt)
- [mxbench.py](../mxbench.py) and [bench.py](../bench.py): prompts, commands and
  timing code for the other three engines
