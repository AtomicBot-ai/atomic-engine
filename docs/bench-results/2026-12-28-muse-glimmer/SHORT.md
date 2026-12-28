# Muse Glimmer on the ten original short prompts

This study predates the last kernel changes. The [individual prompt results](MATRIX.md)
include the later measurements for code-115.

These are the same inputs as the first round of the 101.65 tokens/s
Mac test. They cover two tasks each in code, knowledge, math, dialogue
and JSON. Each worker read 2,488 prompt tokens across ten requests,
with no prefix reuse, temperature zero and a 4,096-token context.
We excluded a 192 → 32 warm-up. Generation stopped at EOS or 500 tokens.
The [long code results](README.md) use different prompts.

## Median generation speed

Tokens per second, median of ten individual rates. The first atomic-engine
column used the previous Auto choice with both selectors on CUDA
where a draft model fit. The second uses the measured profile chosen by the revised Auto
policy. Both use the same RC1 run on Metal. Dashes indicate an unsupported
configuration. Only completed ten-request runs enter the table.
[All rates and timings](short.csv) · [Per request](short-requests.csv)

| Hardware | atomic-engine before | atomic-engine selected | llama.cpp | Strata | Magnitude | Basalt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 | 228.43 | 232.95 | 230.20 | 218.36 | 330.94 | 508.39 |
| RTX 4090 | 218.93 | 223.32 | 179.21 | 151.69 | 221.37 | — |
| RTX 3090 | 83.36 | 115.81 | 96.26 | 125.58 | 144.64 | — |
| RTX 5060 Ti | 60.47 | 81.38 | 60.50 | 59.77 | 98.60 | 192.56 |
| RTX 3070 | 32.80 | 32.80 | 34.45 | 2.37 | 28.24 | — |
| RTX 3060 | 32.90 | 32.90 | 33.88 | 31.13 | 52.50 | — |
| NVIDIA GB10 | 79.26 | 79.26 | 69.98 | 58.11 | 87.41 | 136.60 |
| M4 Max | 109.45 | 109.45 | 17.16 | 34.15 | 56.27 | — |

The 3090 and 5060 Ti first used the original executable with only
the DFlash2 selector installed. On the 5060 Ti, eight warps for
the eight-row IQ2_XXS kernel raised the median from 77.97 to 80.96
tokens/s. Shared prefix keys raised it to 81.38, with 378 steps in
each run. All ten generation times fell in the last comparison.
The 3090 median rose only 0.24% with shared prefix keys. We kept the
previous short profile there. On the 5090 the selected column
comes from the isolated shared-key kernel build. We then built the combined
version and checked startup with both networks on the 3060, 3090, 5060 Ti
and 5090. The latter generated all 500 tokens on code-115 in 3,086.8 ms
after the first token. The ten-request columns come from the experiments.

The 4090 also used shared prefix keys. Its median went from 218.93
to 223.32, with 329 steps in each run. The difference from Magnitude
is small. On the 5090, a separate experiment combining SwiGLU with
down-projection input packing took 3,098.1 ms on code-115 versus
3,078.3 ms. We kept the original path.

## Median prompt speed

Input tokens per second, on the same ten requests.

| Hardware | atomic-engine selected | llama.cpp | Strata | Magnitude | Basalt |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 | 2198.98 | 3178.76 | 3311.37 | 2762.21 | 1244.20 |
| RTX 4090 | 1650.31 | 2386.56 | 2423.61 | 1884.51 | — |
| RTX 3090 | 859.97 | 1235.17 | 862.84 | 1013.43 | — |
| RTX 5060 Ti | 635.17 | 899.74 | 942.43 | 799.38 | 829.69 |
| RTX 3070 | 224.36 | 697.61 | 7.70 | 575.86 | — |
| RTX 3060 | 301.00 | 433.06 | 265.50 | 358.60 | — |
| NVIDIA GB10 | 542.68 | 871.25 | 482.87 | 815.58 | 559.34 |
| M4 Max | 190.26 | 184.52 | 192.76 | 235.02 | — |

On the 8 GB RTX 3070, Magnitude's Auto planner reported
`drafterWithheldReason: DoesNotFit`. It proposed zero tokens. We
inferred one step per output token after the first. The atomic-engine
worker used MUSERP01 and kept 50 of 52 feed-forward layers on the GPU.
Generation took 52.33 s versus 60.48 s for Magnitude, but prompt
processing took 10.75 s versus 4.07 s. The two phases summed to
63.08 s for 1,706 output tokens versus 64.55 s for 1,719. On this card
llama.cpp used ngram-mod and accepted 144 of 310 proposals. Its two
phases took 49.42 s for 1,698 output tokens. These figures exclude
setup and do not isolate the contribution of any one selector.

## What does each small network contribute?

We changed one selector at a time on the ten short prompts. Each row
uses atomic-engine Auto. Rates are tokens/s after the first token, and
time is total generation time. [Paired requests](selectors.csv)

| GPU | Selector | Learned scores | Median | Aggregate | Steps | ms/step | Accepted/offered | Time (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 | DFlash2 selector | off | 231.02 | 196.68 | 409 | 20.55 | 1251/2863 | 8.405 |
| RTX 5090 | DFlash2 selector | on | 232.95 | 208.24 | 379 | 20.94 | 1280/2653 | 7.938 |
| RTX 3060 | MUSERP01 | off | 32.38 | 32.17 | 1131 | 45.22 | 514/974 | 51.142 |
| RTX 3060 | MUSERP01 | on | 32.90 | 32.25 | 1146 | 44.51 | 499/882 | 51.010 |
| RTX 3070 | MUSERP01 | off | 33.15 | 32.71 | 1118 | 46.48 | 582/987 | 51.967 |
| RTX 3070 | MUSERP01 | on | 32.80 | 32.41 | 1141 | 45.86 | 555/899 | 52.332 |

On the 5090 the control kept DFlash2, the top 16 candidates at each
depth, the repeat bonus and the eight-position verification kernel.
We skipped the 1,634-parameter network, leaving its residual and
missing-candidate scores at zero. Both runs generated 1,663 tokens.
The network needed 30 fewer steps, which outweighed a slightly longer
average step. Aggregate speed rose 5.88%. The median rose only 0.83%.
This comparison includes the effect on which branches were verified.

For MUSERP01 both runs used the same executable and the same
four-position repeat tree. Neither loaded a draft model. The control used the longest match.
On the 3060 both runs generated 1,655 tokens. The network inspected
92 fewer proposals but needed 15 more steps. The 0.26% aggregate gain
falls within the uncertainty of a single pass. On the 3070 the learned
selector was 0.93% slower by aggregate rate. The starting temperature
differed by 17 °C and the outputs by four tokens. Neither comparison
shows a clear benefit for MUSERP01. These comparisons do
not measure output quality or the impact on other prompt sets.

## Which selector to load

The worker chooses a profile at startup, before it knows the next prompt.
MUSERP01 uses 1,601 learned parameters to choose completions from repeated
text. The Q4_0 assistant uses a 1,634-parameter selector to choose seven
candidates. A missing assistant still allows the repetition network.

The selector comparison below holds the 5060 Ti kernel at two warps.
The table sums prompt and generation time in seconds for both sets.
Each of the ten short and three long requests counts once. Outputs differ
in length, so we also report output tokens per second including prompt
time. This mix is a workload assumption. On long code alone the 3090 was
faster with MUSERP01.

| GPU | Network | Short (s) | Long (s) | Total (s) | Output/s including prompt |
| --- | --- | ---: | ---: | ---: | ---: |
| 3060 | MUSERP01 | 59.23 | 84.36 | 143.59 | 21.97 |
| 3060 | DFlash2 | 59.38 | 87.56 | 146.93 | 21.62 |
| 3090 | MUSERP01 | 23.40 | 32.83 | 56.22 | 56.19 |
| 3090 | DFlash2 | 18.07 | 34.65 | 52.72 | 59.69 |
| 5060 Ti | MUSERP01 | 31.53 | 41.51 | 73.04 | 43.05 |
| 5060 Ti | DFlash2 | 27.73 | 41.20 | 68.93 | 45.89 |

DFlash2 on the 3060 reached 38.92 tokens/s by the short median, but
the ten requests took about the same time. We kept MUSERP01 there.
The 3090 and 5060 Ti now prefer DFlash2 when the assistant and selector
fit. The 4090, 5090 and GB10 already preferred it. The 3070 uses MUSERP01.

## Time and useful output per step

A step verifies a set of proposed tokens, then commits the accepted
path. We divided total generation time and total output after the first
token by the number of steps. Dividing tokens per step by seconds per
step gives the aggregate rate. It gives more weight to longer replies
than the median above.

| Hardware | Engine | ms/step | Tokens/step | Aggregate tokens/s |
| --- | --- | ---: | ---: | ---: |
| RTX 5090 | atomic-engine | 20.94 | 4.36 | 208.24 |
| RTX 5090 | Magnitude | 14.77 | 3.61 | 244.18 |
| RTX 5090 | Basalt | 14.92 | 7.27 | 487.00 |
| RTX 4090 | atomic-engine | 24.09 | 4.98 | 206.59 |
| RTX 4090 | Magnitude | 25.57 | 4.60 | 179.80 |
| RTX 3090 | atomic-engine | 46.50 | 4.98 | 107.01 |
| RTX 3090 | Magnitude | 32.46 | 4.00 | 123.09 |
| RTX 5060 Ti | atomic-engine | 60.29 | 4.37 | 72.53 |
| RTX 5060 Ti | Magnitude | 51.41 | 4.04 | 78.62 |
| RTX 5060 Ti | Basalt | 39.27 | 7.27 | 185.05 |
| RTX 3070 | atomic-engine | 45.86 | 1.49 | 32.41 |
| RTX 3070 | Magnitude | 35.39 | 1.00 | 28.26 |
| RTX 3060 | atomic-engine | 44.51 | 1.44 | 32.25 |
| RTX 3060 | Magnitude | 85.08 | 3.61 | 42.39 |
| NVIDIA GB10 | atomic-engine | 62.18 | 4.37 | 70.33 |
| NVIDIA GB10 | Magnitude | 64.38 | 5.06 | 78.67 |
| NVIDIA GB10 | Basalt | 55.37 | 7.27 | 131.23 |
| M4 Max | atomic-engine | 54.27 | 5.98 | 110.11 |
| M4 Max | Magnitude | 86.07 | 4.82 | 55.99 |

* The 5090 and 3090 produced more tokens per step than Magnitude.
  Verification and drafting together took longer. On GB10 the gap
  came from fewer tokens per step. On the 4090 the two medians were
  close and atomic-engine had the higher aggregate rate.
* On the 5090, sampling 30 of 148 steps on code-115 with CUDA events
  put 9.29 ms in feed-forward work, 8.99 ms in attention including
  projections, 3.26 ms in the draft and 0.83 ms in the output head.
  Instrumentation added 0.65% to generation time. Four queries now
  share each prefix key, in tiles of 64, on this GPU at positions
  128–1024 while the entire prefix fits. The branch-specific tail
  and softmax still use the original order. On code-115, speed rose
  from 151.09 to 162.10 tokens/s. Across ten prompts generation time
  fell from 8,246.0 to 7,937.9 ms with the same 379 steps.
* Basalt took 73 steps on code-115 compared with atomic-engine's 148 on the
  5090. At 20.94 ms per step, matching Basalt's aggregate 487 tokens/s
  would require 10.2 committed tokens per step. atomic-engine can commit at
  most eight with its current tree. A wider tree could also cost more
  time per step. We have no isolated measurement of its effect.

## Can prompt lookup fill another eight positions?

We checked the existing output streams offline. A 4 ms gap separated
steps. The longest gap within a step was 0.90 ms and the shortest
between steps was 19.63 ms. Counts matched the number of proposals
divided by seven on each request. The [per-request counts](short-history.csv)
show how often a full step could have used an earlier eight-token match.

On the 5090, 84 of 379 steps emitted eight tokens. Of those, 82 had
more output to follow. For 32, the anchor and seven accepted tokens
occurred together earlier in the prompt or generated text with at
least one following token. Continuing from the latest match would
have predicted 170 extra tokens correctly on the recorded boundaries.
Choosing the best previous match in hindsight would yield 178.
On code-115 alone only two steps had matches, with ten extra tokens.

These counts describe potential matches. They do not predict speedup.
Taking extra tokens changes subsequent steps, and searching and
verifying a wider block costs time. The current tree stores eight nodes,
the selector scores seven proposals, and the draft ring reserves eight
positions. A 16-position verifier also needs a new IQ2 path. Changing
the window alone would exceed those limits.

## Comparison with the 101.65 tokens/s Mac result

For each request we stopped the clock at token 128 or EOS in the same
stream. This table divides all tokens after the first by total elapsed
time in that slice. The historical Mac run reused 128 input tokens and
stopped at 128 output tokens. The new run reads the input afresh.
Grouped streaming events can cross the boundary, especially with
Magnitude. See the [Mac controls](README.md) for GPU clocks and acceptance.

| Hardware | atomic-engine selected | llama.cpp | Strata | Magnitude | Basalt |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 | 219.47 | 197.05 | 189.35 | 279.85 | 462.72 |
| RTX 4090 | 199.16 | 154.88 | 119.55 | 174.82 | — |
| RTX 3090 | 103.02 | 86.79 | 99.54 | 128.75 | — |
| RTX 5060 Ti | 77.02 | 55.39 | 56.09 | 80.52 | 174.52 |
| RTX 3070 | 30.17 | 35.22 | 2.13 | 28.28 | — |
| RTX 3060 | 31.40 | 29.93 | 27.41 | 46.89 | — |
| NVIDIA GB10 | 74.66 | 62.50 | 44.56 | 76.40 | 123.38 |
| M4 Max | 103.08 | 15.61 | 30.26 | 53.12 | — |

## Measurement limits

Strata 0.1.94 used DFlash2 Q4_0 with suffix lookup and automatic
placement. We disabled repacking on the Mac. Its raw round count
includes the first token. The CSV omits derived step metrics for
Strata and llama.cpp. llama.cpp used b13368 on NVIDIA with DFlash2
Q4_0 and up to seven proposals where memory allowed. The Mac used
llama.cpp b10809 with DFlash2 Q4_0. Both engines report
generation time after the first token.

atomic-engine used Auto throughout. The NVIDIA target was GSQ-RCO IQ2_XXS_XS
for atomic-engine and Magnitude 0.3.56, and IQ4_XS on the M4 Max. Magnitude used
its own draft policy and the rendered prompt text matched. Its API hides
the input IDs. [Basalt v0.11.0](https://github.com/jesdga95/basalt/blob/v0.11.0/docs/models/museglimmer.md#stq-packs)
used STQ-2.00bpw-Attn2.50, INT8 KV, DFlash2 spec 16 and lookup 3. The
formats, draft policies and generated answers differ. These timings do
not establish equal quality or isolate the effect of a single feature.

atomic-engine and Magnitude report decode time after the first token. For
Basalt we timed the first through last streamed token and excluded
the initial window from its round count. atomic-engine rounds use the logged
repeat calls or the number of proposals divided by seven. Magnitude
rounds include prompt lookup. On the 5090 the Basalt start sample showed
94% GPU utilization with 32,108 MiB free. We lack continuous telemetry
to rule out other activity. Each profile used a single pass.

The frozen inputs.json including warm-up has SHA-256
`03b6014258741dfb398064eda620184397fdd1c22ee810e208cc72531fe2cdef`.
The selected flag in the CSV identifies each atomic-engine profile in the
second column. The other rows retain the earlier profiles for comparison.
