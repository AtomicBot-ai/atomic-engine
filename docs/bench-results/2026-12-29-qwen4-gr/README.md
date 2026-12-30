# Qwen4-35B-A3B gated residual mixing and RMSNorm on RTX 4070 Laptop

Median time to the first token from the native GEN request, with CUDA event timing and buffer checks off.
Three observations per variant at 8192 tokens and two at 32768. The shorter run selected P for the longer one.

| Input | A, baseline | R, reuse packed input | P, normalize and pack once | Time saved by P |
| ---: | ---: | ---: | ---: | ---: |
| 8192 | 4.102 s | 3.994 s | 3.853 s | 6.1% |
| 32768 | 15.465 s | — | 14.430 s | 6.7% |

Windows 11 Pro, i7-14700HX, 64 GB RAM, RTX 4070 Laptop 8 GiB, driver 621.47, CUDA 13.1.
Qwen4-35B-A3B AD-IQ2_XS, 3000 fixed expert slots, FP16 KV, context 33792, prompt batch 1024, MTP enabled.
Same [synthetic code and logs](../2026-12-29-qwen4-pcie/) and [timing method](../2026-12-29-qwen4-layers/).
We warmed the model with 256 tokens and used no prefix reuse. Times exclude model load and tokenization.
The changes apply only to prompt reading in the benchmark build. Other inputs, automatic placement,
different weight formats, other models and other GPUs were outside this comparison.

The seven intermediate buffers matched bit for bit in all 640 calls per variant at 8192 tokens and
2560 calls for P at 32768. All 248320 first-token logits and the eight greedy output IDs matched the
baseline at each length. This check covers those prompts and buffers. We did not compare later logits,
measure sustained generation or evaluate answer quality.


## Time inside the gated residual path

One CUDA timeline per case. Times in milliseconds summed over all main layers, before attention and before MoE.
Preparation includes the residual update where needed, RMSNorm and packing. Products include the down,
injection and up projections plus SiLU. Mixing includes writing both FP32 and Q8_1 outputs.
Intervals on the main stream include stalls. Other GPU work can overlap.

| Input | Case | Preparation | Products and SiLU | Mixing | Total |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8192 | A | 503.8 | 261.0 | 241.2 | 1006.0 |
| 8192 | R | 383.7 | 268.2 | 242.6 | 894.5 |
| 8192 | P | 186.0 | 273.6 | 252.8 | 712.4 |
| 32768 | A | 2004.2 | 1066.1 | 956.6 | 4026.9 |
| 32768 | P | 743.4 | 1121.1 | 1002.3 | 2866.9 |

The gain came from input preparation. At 32768 tokens it saved 1261 ms, while the products and mixing
together took 101 ms longer. The full gated residual path took 28.8% less time. These intervals include
profiling overhead, so use the separate first-token measurements for the user-visible effect.

## How the experiment works

* A uses the original gated residual path. Two Q5_K matrices read the same normalized input.
  Each prepares its own INT8 activation buffer.
* R prepares that buffer once and passes it to both matrix products.
* P also combines RMS normalization and INT8 packing. It saves the reciprocal RMS for each of the
  four streams. The mixing kernel uses those factors and the original state to compute the normalized
  FP32 values again, in the same order. Eight thread blocks split the 2048 output positions of each token.
  This avoids writing a 32 MiB normalized matrix per full pack and reading it back for packing.
  The scratch allocation stays in place. The final Q8_1 output is still written.

U and V run A alongside R and P respectively on the same input at each call. They require 96 MiB of
extra scratch and are excluded from timing. The seven sticky flags in `GR_CHECK` record any bit mismatch
in the updated state, packed input (repacked from A's normalized values), activated low-rank vector,
injection weights, gates, mixed FP32 output or Q8_1 output. Only U and V compare intermediate buffers.
There are two calls per layer for 40 main layers per pack. The last pack has 1023 rows.
The draft pass and the separate final prompt token use the original path.

## Reproduction

Use a disposable checkout of atomic-engine `b563bd21f` with the [PCIe diagnostic](../2026-12-29-qwen4-pcie/).
Use the same model, build settings and expert profile as that run. Start with a clean environment and
output directory, the CUDA runtime on PATH and QWEN4_GGUF set to the model path.
Apply the [layer timing patch](../2026-12-29-qwen4-layers/profile.patch) first.
The [experiment](gr.patch) is specific to this CUDA configuration and model geometry.

```powershell
$bench = 'docs/bench-results/2026-12-29-qwen4-gr'
git apply docs/bench-results/2026-12-29-qwen4-layers/profile.patch
git apply "$bench/gr.patch"
cmake --build build --target strata-poly
python "$bench/bench.py" short 3000 a8 U8 V8 r8 p8 A8 R8 P8 P8 A8 R8 R8 P8 A8
python "$bench/bench.py" long 3000 a32 V32 p32 A32 P32 P32 A32
python "$bench/summarize.py" short long
```

[Results](results.csv) include prompt hashes, output IDs, timing and logit comparisons.
[Events](events.csv) lists CUDA intervals. [Selected stderr lines](stderr.txt) include cache hashes,
call counts and the U/V comparisons. The scripts keep the raw logits and request traces locally.
An initial attempt used a stale executable that rejected the first U request. We excluded that attempt
and rebuilt the changed sources before collecting these results.
