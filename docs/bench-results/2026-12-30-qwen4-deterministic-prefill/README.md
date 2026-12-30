# Deterministic Qwen4 prefill on RTX 4070 Laptop

With embedded MTP and prefix checkpoints enabled, atomic-engine read fresh
1024-token prompts at 1735 instead of 1169 tokens/s (+48.4%). Median time
to the first token fell from 881 to 595 ms. A 64-token answer finished in
1347 instead of 1635 ms. The two configurations used the same 3846 expert
slots. All 17 requests in the faster configuration matched the reference
first logits, output IDs and MTP counts.

## Where the time went

| Mode | GPU slots | Prefill, ms | Tokens/s | Expert uploads, GiB | Snapshot call, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| plain, no MTP or checkpoints | 4182 | 826.5 | 1239 | 4.139 | 0 |
| capped, same with fewer slots | 3846 | 857.0 | 1195 | 4.380 | 0 |
| mtp, embedded MTP only | 3846 | 860.2 | 1190 | 4.394 | 0 |
| base, MTP and checkpoints | 3846 | 875.8 | 1169 | 4.394 | 10.1 |
| ring, early two-part staging | 3846 | 648.8 | 1578 | 4.964 | 9.9 |
| fast, next layer and trunk-sized ring | 3846 | 590.3 | 1735 | 5.348 | 9.0 |

The [earlier comparison](../2026-12-30-deterministic-mtp/) changed placement,
MTP and checkpointing together. Here reducing the slot count alone cost
30.5 ms and increased expert uploads by about 247 MiB. Enabling MTP at
the smaller slot count added 3.2 ms in this sample. Its extra layer can
change which experts occupy those slots. The checkpoint call took about
10 ms, including any wait for queued work. The medians come from separate
launches and cannot attribute every millisecond. Small differences can be noise.

## How to use it

Keep `--deterministic`, temperature zero and native MTP. With the default
1024-row prompt batch add the following options to the CUDA worker.

```text
--stage-ring 1 --stage-next 1 --stage-ahead 1023 --stage-read-mib 256
```

A 1024-token request reads 1023 tokens in one batch, then evaluates
the last token for logits. The default 1024-row threshold misses that
batch. The ring control lowers the threshold and alternates the two halves
of the staging buffer within a layer. The fast mode also uses the layer
loop for one batch, plans each half using the main layers' expert sizes
and starts the next layer's first transfers as each half becomes free.
Only the draft attention cache runs during a prompt read. The draft's
larger experts do not need space in these halves.

This adapts the single-call and ring sizing changes from the sibling
`Ooooze/research-qwen4-quant-speed` workspace at b563bd21f. The single call
keeps the existing 128 MiB staging buffer. It can use additional transfer
rounds after the two prefetched rounds. The next layer checks the expert
IDs and waits for each half to be ready. Only eligible single-GPU CUDA
Qwen4 workers with fixed placement, embedded MTP and exact MMQ splits
take this path. Ordinary defaults are unchanged. The 256 MiB read cap
in all six modes limits staging for longer inputs.

The fast mode sent 21.7% more expert bytes than base. Uploads can overlap
computation, but this trade may differ on other PCIe links. The counter
tracks expert copy payloads, excluding PCIe overhead and other traffic.
Generation was 83.21 versus 83.83 tokens/s. An immediate repeat reused
1023 tokens and took 23–24 ms to the first token in both modes.

## Checks and limits

Both base and fast ran twice, in fresh processes. We compared SHA-256
of all 248320 first-token FP32 logits, all 64 generated IDs and accepted
and proposed counts against the first base launch for each input.
Cases included immediate reuse, an intervening request, a different
last token and two 2304-token branches sharing 2128 IDs. We reversed
the branch order so each ran once from scratch and once with 2048 tokens
reused. The two warm branches took 457–458 ms to the first token with
fast and 519–524 ms with base. The four ring and four MTP-only requests
also matched base. No claim is made about logits after the first token,
other models or hardware, cancellation or answer quality.

Windows 11 Pro, GeForce RTX 4070 Laptop 8 GiB, Core i7-14700HX, 64 GB RAM,
CUDA 13.1 Release SM89. The model was Qwen4-35B-A3B AD-IQ2_XS with
`qwen4exp-40x256.prof`, 4096 context, 13 CPU workers and memory-mapped PLE.
Each process had one warmup, then three fresh synthetic 1024-token prompts
with 64 output tokens. Medians use only those three prompts per launch,
six observations each for base and fast. The order was plain, capped, mtp,
base, ring, fast, fast, base. Read time comes from `DONE`. The client times
from sending `GEN` to the first token and to `DONE`. Generation uses the
63 intervals from the first to last token. The benchmark writes first
logits after sending the first token. That cost is in generation and total
time for all modes. Model loading is excluded.

## Reproduction

Run `python summary.py runs` here to check the [saved observations](runs/).
For a new measurement, apply [measure.patch](measure.patch) to the working
source in a disposable copy. The patch only adds counters and a logits
dump for this study. Build `strata-poly` in Release with CUDA for SM89,
`STRATA_GEOMETRY=q4_lite`, `STRATA_BUILD_POLY=ON` and
`STRATA_POLY_NEMOCHONK=ON`. Put `build/strata-poly.exe` and the profile
in the same build folder. Set `QWEN_GGUF` to the model file. Start from
a clean output directory containing that build folder with CUDA on PATH.
Run [bench.py](bench.py) by path in the repository so it can import the
[prompt generator](../2026-12-29-memory-speed/measure.py), then run
`python path/to/summary.py .`. The worker must have room for 3846 slots.
