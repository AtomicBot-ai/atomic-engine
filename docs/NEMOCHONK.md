# NemoChonk Nano on CUDA

This experimental text path in `strata-poly` is off by default. It targets the
[AtomicChat IQ2_M GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/tree/bba6846a4e3ac82f21905d03d70607fab2810fda/NemoChonk-Nano-95B-A7B-Preview-IQ2_M)
of Mistral 5 Nano Preview (95B-A7B). Read the model's
[license](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/blob/bba6846a4e3ac82f21905d03d70607fab2810fda/LICENSE.md)
before use. The single file is 34,709,497,440 bytes. Its SHA-256 is
`c2dd934ffc6a39a110ba631eacce42eba028d86d7238b731d33153f4380ebd02`.

## One question

In a CUDA development shell, build from the repository root. Replace the CUDA architecture
with the one for your GPU. The example uses an RTX 4070 Laptop. Use `120-real` for an RTX 5090 Laptop.

```sh
cmake -S engine -B build-nano -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89-real -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_POLY=ON -DSTRATA_POLY_NEMOCHONK=ON -DSTRATA_BUILD_TESTS=OFF
cmake --build build-nano --target strata-poly
python terminal/tools/nemochonk.py --prefill-batch 256 --engine build-nano/strata-poly.exe --model NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf "What is 2 + 2? Answer with just the number."
```

On Linux omit `.exe`. Python needs `regex`. The helper uses the model's Tekken vocabulary,
sets reasoning effort to `low` and prints the final answer. It allows 256 generated tokens,
including reasoning. Increase `--max-new` if the answer is cut short. The combined limit is
2,048 tokens. Within that window all positions are visible to the attention layers.
Longer sequences need the model's sparse indexer, which this path does not implement.

## Faster prompt processing

Both the Python helper and the engine accept `--prefill-batch N` from 1 to 256.
The default is 1. Try 256 for longer prompts. If memory is tight, try 64.
This sets how many tokens from one prompt the GPU processes together. The
2,048-token context limit and the number of generated tokens stay the same.

At each layer the engine batches matrix products, keeps the recurrent updates
in token order and groups the routed tokens by expert. Tokens in a group can
share one upload of that expert's weights. Two buffers let the next copy run
while the GPU works on the previous group. The result rows go back into the
original routing order before the weighted sum.

Bigger batches need more scratch space and can displace an expert matrix from
VRAM. One-shot mode caps the allocation at the actual prompt length. With
`--serve`, the engine reserves space for the configured batch at startup.
The first prompt may spend much of its time reading weights from disk.

## Keeping the weights in memory

Use `strata-poly --serve --nemochonk --model PATH --prefill-batch 256` for the text line protocol. Wait for
`READY 2048`, send `GEN 256 temperature=0 ID,ID,...` with the full prompt, and read
`T` token IDs up to `DONE`. The raw IDs include reasoning. Send `QUIT` to exit.
Only one request runs at a time. Each new prompt resets the recurrent state and overwrites
the attention cache. There is no prefix reuse, mid-request cancellation, grammar,
vision, draft model, or automatic setup registration.

The [llama.cpp model graph](https://github.com/ggml-org/llama.cpp/blob/80ca635e13fe0baadbb82861e5937b0400ce7ba2/src/models/nemochonk.cpp)
is the math reference. This implementation uses Strata's GGUF reader and CUDA matrix kernels.
The shared matrices stay on the GPU. The engine budgets 1,536 MiB of free VRAM and places
whole expert matrices in the remaining space. For matrices left in the mapped file it copies
only the ten selected experts per layer per token. This can cause disk reads on a cold start.
On Windows, when available RAM is smaller than the model file, the loader uses an 8 MiB
buffer to upload GPU-resident expert matrices. This limits RAM use during loading.
