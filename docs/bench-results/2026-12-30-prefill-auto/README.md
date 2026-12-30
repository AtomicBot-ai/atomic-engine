# Automatic CUDA prefill in atomic-engine

The worker now chooses how to copy experts for each read. A blanket
early upload slowed down ordinary Qwen3.6 and LFM2.5. With fixed expert
placement it helped all three models.

## RTX 3070 8 GiB, Linux, Core i5-12400F

Control → automatic. Rates are new prompt tokens per second. Time to first
token is measured at the native worker pipe, after loading the model. The
1024-token figures are medians of three fresh prompts per worker. At 2048
tokens there was one prompt per worker. Compare within a row only.

| Model | Mode | Slots | 1024 tok/s | First token, ms | 2048 tok/s | First token, ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 AD-IQ2_XS-PLE | ordinary | 5310 | 1464 → 1739 | 702 → 594 | unchanged path | — |
| Qwen3.6 UD-Q3_K_M | ordinary | 3620 | 1299 → 1391 | 790 → 738 | 1424 → 1606 | 1441 → 1277 |
| LFM2.5 UD-Q4_K_XL | ordinary | 1032 | unchanged path | — | 2159 → 2714 | 949 → 755 |
| Qwen4 AD-IQ2_XS-PLE | deterministic | 4807 | 1433 → 2148 | 716 → 478 | 2184 → 2314 | 939 → 886 |
| Qwen3.6 UD-Q3_K_M | deterministic | 3353 | 1088 → 1293 | 944 → 793 | 1096 → 1280 | 1869 → 1600 |
| LFM2.5 UD-Q4_K_XL | deterministic | 1062 | 1320 → 1543 | 776 → 665 | 1478 → 2400 | 1386 → 854 |

In all 18 deterministic pairs the complete first-token FP32 logits
hash, all 16 generated IDs and both draft counts matched. This includes
a 256-token warmup and a 512-token read inserted between longer inputs.
Ordinary runs had differences even at temperature zero, including during
warmup with automatic staging inactive. These measurements do not establish
answer quality, repeatability in ordinary mode or equality of later logits.

## Choosing a schedule

The first candidate used a two-part upload buffer, a 1023-row threshold
and a 256 MiB growth cap. The last input token is evaluated separately.
For ordinary Qwen4, that saved 108 ms to first token at 1024 tokens but
increased median expert uploads from 1.82 to 4.30 GiB. At 2048 tokens it
gave 1893 against 1903 tok/s, so only single calls qualify.

Ordinary Qwen3.6 fell to 1213 tok/s at 1024 tokens. Its upload counter rose
from 3.48 to 8.07 GiB. Keeping the original threshold and growth limit
while splitting the buffer gave 1360 tok/s in a separate manual trial.
The final automatic run reached 1391 tok/s and uploaded 3.66 GiB.
Ordinary LFM2.5 used the installer's 2048-row batch. At half a batch,
forced early copies gave 1474 tok/s and splitting alone gave 1716 tok/s,
near the 1681 control. The default only changes full or nearly full calls.
The counters are engine-requested expert copies, not physical bus traffic.

## Records and reproduction

[Initial comparisons and manual trials](runs/candidate/) used one worker per
configuration. We rechecked the [changed ordinary paths](runs/) on the same
card after narrowing the conditions. The Qwen4 recheck covered the warmup
and 2048 tokens. Its 1024 result and all fixed results come from the initial
comparison. [Selection logs](selection.json) record the actual decisions.
An explicit manual ring has automatic selection disabled.

Run `python3 summary.py runs` here with Python 3.10 or newer. To measure
a new build, use a disposable checkout and apply [the selection probe](selection.patch)
and [the first-logit probe](../2026-12-30-qwen4-deterministic-prefill/measure.patch)
with `patch -p1`. Follow the [same model and build instructions](../2026-12-30-prefill-vast/#reproduction)
for SM86 with CUDA 12.8 and Nano disabled. Run
`python3 /path/to/compare.py q4 q36 lfm` from the prepared run directory.
The control uses `--stage-ring 0`. Ordinary workers use the default and
fixed workers pass `--auto --deterministic`. All runs use a 4096-token
context, no reused prefix and 16 output tokens. Only ordinary LFM uses
a 2048-row batch. The other workers use 1024. No throughput claim for
generation, other hardware or concurrent clients follows from this run.
