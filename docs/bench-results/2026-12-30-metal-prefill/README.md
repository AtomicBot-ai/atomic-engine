# Metal expert staging on M4 Max

This study predates the [fix for grouped MoE prefill](../2026-12-30-metal-agg/).

Keep the existing Metal double buffer. The CPU already fills one half
while the GPU can read the other. Both halves received work with the
default settings. Switching it off changed some answers on longer inputs.

Lowering the early loading threshold by one row is a separate choice.
It helped Qwen4 on warmed 1024-token prompts. LFM2.5 showed little
additional benefit. These results do not justify a new global default.

## Speed

Prefill rates are in tokens/s. The first rate column uses all six fresh
1024-token requests per mode. The next five columns use only the second
pass, three fresh 1024-token requests per mode. The final column covers
2048 tokens in both passes. All values are medians.

| Model | Mode | 1024 both passes | 1024 pass 2 | First token, ms | 64 tokens, ms | Generation, tok/s | Ring wait, ms | 2048 both passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | Off | 1245 | 1246 | 823 | 2041 | 56.7 | — | 1325 |
| Qwen4 | Auto | 1067 | 1205 | 850 | 2172 | 54.4 | 123.64 | 1389 |
| Qwen4 | Early | 1302 | 1294 | 794 | 2090 | 47.3 | 0.01 | 1404 |
| LFM2.5 | Off | 1524 | 1522 | 673 | 1798 | 55.1 | — | 1872 |
| LFM2.5 | Auto | 1714 | 1731 | 592 | 1680 | 57.9 | 77.98 | 2057 |
| LFM2.5 | Early | 1749 | 1729 | 593 | 1670 | 58.4 | 12.94 | 2070 |

In pass two, Qwen4 Early reduced median time to the first token by
56 ms compared with Auto. The first fresh request still took 2476 ms
to read versus 1057 ms with Auto. Across both passes, considering only
the second and third fresh inputs per launch, prefill went from 1185
to 1331 tokens/s. Generation varied across launches. There was no
consistent gain in generation from lowering the threshold.

On LFM2.5 the default ring improved pass-two prefill by 14% over Off.
Starting earlier reduced ring wait, but the median host wait at the
router increased from 484 to 556 ms. First-token latency stayed within
1 ms of Auto. These waits overlap GPU work and cannot be added to GPU
time. Buffer sizes stayed at 262 MiB on Qwen4 and 421.5 MiB on LFM2.5.

## Output checks

We compared the SHA-256 of every first-token FP32 logit vector, all 64
output IDs and the accepted and proposed draft counts. Both branches had
the same outputs when read fresh or restored within each mode. Early
matched Auto on all 36 requests across the two models. Off changed the
first logits on the 2048-token prompt and both 3072-token branches for
both models in both passes. At 2048 the first differing output token
was number 16 for Qwen4 and number 25 for LFM2.5. One Qwen4 branch kept
all 64 IDs despite different first logits. No later logit vectors were
compared.

We isolated the 2048-token discrepancy with four extra requests, one
per model and ring setting. We set `STRATA_METAL_MOE_AGG=0` to run the
two prompt batches without grouping their expert work. Auto and Off then
matched each other exactly on both models. The ungrouped results differed
from both grouped results. These cold probes check outputs only.

This points to an interaction with multi-batch MoE aggregation. Splitting
the staging buffer also changes the number of experts processed together
in [engine.cpp](../../../engine/src/poly/engine.cpp). The measurements
do not establish which arithmetic path is more accurate or prove a race.
Keep staging and aggregation settings fixed when checking reproducibility.

## Method

Apple M4 Max with 40 GPU cores and 48 GiB of unified memory, macOS
27.2.1, AppleClang 21, 11 CPU workers. Local Release build of atomic-engine
from b563bd21f with the working tree's deterministic and memory changes.
One Metal binary, one request at a time, temperature zero, 4096 context,
1024 prompt batch, 64 output tokens, deterministic mode and
`--ram-experts-mib -1`. This last setting maps cold expert weights from
the GGUF. It may increase swap use under memory pressure.

We forced partial expert placement with `STRATA_GPU_EXPERTS`. Each launch
reported the same slot count and expert-set fingerprint within its model.
Qwen4-35B-A3B AD-IQ2_XS used 768 of 10496 slots, the bundled
`qwen4exp-40x256.prof`, memory-mapped PLE and embedded MTP with window 2.
LFM2.5-24B-A2B (local GGUF, 14,876,901,632 bytes, matching the UD-Q4_K_XL file size) used 512 of 2432 slots without a draft model. These limits
exercise staging even if a larger cache would fit. The results do not
predict performance with all experts resident or automatic cache sizing.

- **Auto** uses the built-in Metal staging settings.
- **Off** adds `--stage-ring 0`.
- **Early** keeps the ring and adds only `--stage-ahead 1023`. The final
  prompt token is evaluated separately, so this lets the first 1023 rows
  of a 1024-token prompt start preparing experts before routing finishes.
  The CUDA-only Qwen4 single-call pipeline was outside this experiment.

Each model ran in fresh processes in order Auto, Off, Early, Early, Off,
Auto. Each launch had a 256-token warmup, three distinct fresh 1024-token
requests, an exact repeat, fresh 1025 and 2048 requests and two 3072-token
branches sharing 2128 IDs. Reversing the branch order on the second pass
tested each input cold and with 2048 tokens restored. The repeat restored
1023 tokens. Inputs are synthetic. Loading, warmup and exact repeats are
excluded from the fresh medians.

We did not control the file cache. System-wide swap usage grew from
about 13.3 GiB before Qwen4 to 18.1 GiB during LFM2.5. Two larger
cache requests failed at load before timed runs began. With the local
Qwen4 Q4_K_M the worker reported 895 MiB available for 6144 slots
requiring 12149 MiB. With IQ2_XS it reported 968 MiB available for 4096
slots requiring 3860 MiB. These were the worker's budget estimates. The first 256-token Qwen4
warmup took 9.45 s and its first 1024-token prefill took 2.48 s. We show
both the full sample and the second pass to expose this bias. Two launches
per mode cannot isolate background load, storage or thermal effects.

The worker reports prompt time. The client records time from sending the
request to the first token and to completion. Generation covers 63 intervals
between the first and last tokens. Dumping the first logits after emitting
the first token adds overhead to generation in every mode. The two half
counters count submissions on each side of the staging buffer during prefill.
Ring wait measures time spent in `metal_stage_wait`. Router wait includes
pending GPU work before the routing event. Neither measures isolated kernel
time. Off bypasses the ring wait entirely.

## Reproduction

Apply [measure.patch](measure.patch) with `patch -p1` in a disposable copy
of the working tree. Build the Metal worker with Apple's metal-cpp 26 headers.

```sh
cmake -S engine/metal -B build -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_METAL_POLY=ON -DMETAL_CPP_DIR="$PWD/metal-cpp"
cmake --build build --target strata-poly -j 8
cp terminal/data/profiles/qwen4exp-40x256.prof build/
```

Link the model files as `q4.gguf` and `lfm.gguf` beside the build folder.
Keep [metal.py](metal.py) in this repository for the shared
[inputs and case order](../2026-12-30-prefill-vast/bench.py). Use a fresh
directory for measurements. Existing JSON runs are skipped.

```sh
python3 -B "$study/metal.py" q4 768
python3 -B "$study/metal.py" lfm 512
python3 -B "$study/metal.py" lfm 512 --probe
python3 -B "$study/metal.py" q4 768 --probe
```

Here `study` is the absolute path to this report directory. Run
`python3 -B summary.py runs` here to compare the [saved records](runs/).
The comparator reports within-mode differences separately and returns a
nonzero status on any mismatch, including the observed cross-mode differences.
