# Muse Glimmer CUDA experiments with atomic-engine Auto

The paired FFN kernel reduced generation time on the RTX 5060 Ti and
RTX 5090. The [follow-up comparison](MATRIX.md) also found a gain on
the 3090, 4090 and GB10. Auto pairs outputs on all five GPUs. The default verification
width stays at eight positions. Auto now includes the measured graph
profiles listed in the [source build guide](../../MUSE_GLIMMER.md).

Each row compares one base run with one candidate on the same GPU.
The inputs were code-115 from the [short set](SHORT.md) and
BigCodeBench/760 from the [long set](CONTEXT.md), in windows of 4,096
and 16,384 tokens. Both ended at the limit of 500 output tokens.
The earlier comparison tables keep their original runs.

| GPU | Change | Input tokens | Decode tokens/s | Change | Request ms | Steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 5060 Ti | paired FFN | 494 | 55.31 → 59.82 | +8.15% | 9639.8 → 8963.5 | 148 → 148 |
| RTX 5060 Ti | paired FFN | 8,192 | 45.33 → 48.59 | +7.19% | 20785.8 → 20084.3 | 154 → 154 |
| RTX 5090 | paired FFN | 494 | 161.73 → 168.81 | +4.37% | 3243.2 → 3114.0 | 148 → 148 |
| RTX 5090 | paired FFN | 8,192 | 136.53 → 142.60 | +4.45% | 6167.4 → 6009.4 | 154 → 154 |
| RTX 4090 | FFN graphs | 494 | 203.15 → 203.85 | +0.34% | 2679.9 → 2671.7 | 101 → 101 |
| RTX 4090 | FFN graphs | 8,192 | 126.75 → 128.03 | +1.01% | 7348.7 → 7303.7 | 146 → 146 |
| RTX 4090 | 52-layer graph | 494 | 203.15 → 217.32 | +6.97% | 2679.9 → 2518.2 | 101 → 101 |
| RTX 4090 | 52-layer graph | 8,192 | 126.75 → 131.40 | +3.67% | 7348.7 → 7200.1 | 146 → 146 |
| RTX 5090 | 52-layer graph with paired FFN | 494 | 168.78 → 183.13 | +8.50% | 3114.5 → 2883.1 | 148 → 148 |
| RTX 5090 | 52-layer graph with paired FFN | 8,192 | 142.58 → 150.14 | +5.30% | 6011.6 → 5841.5 | 154 → 154 |
| RTX 5090 | 16 positions | 494 | 161.73 → 95.65 | -40.86% | 3243.2 → 5374.9 | 148 → 147 |
| RTX 5090 | 16 positions | 8,192 | 136.53 → 85.37 | -37.47% | 6167.4 → 8362.7 | 154 → 143 |

[Individual timings, steps and acceptance](cuda-pairs.csv)

All pairs used Linux, the GSQ-RCO IQ2 target, DFlash2 Q4_0, the learned
selector, temperature zero and no prompt reuse. Request time adds prompt
processing and generation, excluding model load and a 32-token warm-up.
Decode uses 499 tokens because the first token comes from prefill. We
reused the eight-position control on the 5090 after checking the source
snapshot, settings and inputs. The long control started with an empty
compute process list but a recent GPU utilization sample of 96%. GPU
clocks were not locked. One pair cannot establish the variance.

## Two FFN outputs per warp

One warp now computes two adjacent output channels from the same
quantized activations. The paired IQ2_XXS gate, up and down projections
use four warps per block when verifying eight positions. Attention
keeps its previous launch configuration. Register use rose from 48 to
64 per thread without spills. All output IDs and proposal counts
matched in the four pairs.

After adding the device check and removing the experimental kernel
logging, we ran code-115 on the 5090. The worker reported paired FFN
and produced the same 500 IDs in 148 steps. The 5060 Ti measurements
used the isolated kernel build.

## Graphs for the FFN portion of each layer

The 4090 captured 52 graphs during warm-up and replayed one per layer
on each step. Creation took about 4.85 ms per process. The measured
requests used 5,252 and 7,592 replays without falling back. Output IDs
matched. The savings of 8.2 and 45.0 ms per request are small. This
experiment left attention, KV updates and the draft outside the graphs.

## One graph across all 52 layers

The Linux CUDA experiments used `STRATA_MUSE_FULL_GRAPH=1`
with Auto on the 3090, 4090, 5060 Ti, 5090 and GB10. The graph captures 1,358 nodes from
layer 0 through layer 51. Each step supplies fresh positions and
tree branches. The graph includes attention, KV writes and FFN.
Drafting, output logits and committing the accepted path stay outside.
Linear steps also use tree attention, so the measurements combine
the change in attention with graph replay.

The 4090 comparison reused the earlier control. On the 5090 we
switched the flag in the same binary with paired FFN enabled in
both runs. All 500 IDs matched in each pair. Every measured step used
the graph. Creation during warm-up took 9.38–10.71 ms on the 4090
and 5.74–5.75 ms on the 5090. Reported free memory fell by 10 MiB
and 6 MiB respectively across creation. We did not measure peak use
or exercise capture failures. Auto now uses the graph on short prefixes
on these five GPUs and on long prefixes on all except the 3090.
The per-layer FFN graphs on the 3060 and 3070 remain experimental.

## Extending the draft to 16 positions

The selector picked seven proposals as usual. A heuristic extended
the deepest branch by eight proposals. The target verified all 16
positions, including the root, in one pass. It used eight positions
near the output limit. The 5090 accepted only 20 of 1,160 additional
proposals on code-115 and 38 of 1,112 on the longer request.
The first seven proposals could also change, so the number accepted
from the extension alone does not measure the net gain.

Mean step time rose from 20.85 to 35.49 ms and from 23.73 to 40.88 ms.
Saving one and eleven steps could not cover the cost. This result
applies to that extension policy. It does not establish what a selector
trained for 15 proposals could achieve. Two small attention cases
matched a CPU reference within 1e-5. EOS and the exact context limit
were not exercised separately.
