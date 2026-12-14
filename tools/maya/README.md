# Project Maya for Atomic Engine

[Back to Atomic Engine](../../README.md)

## Run DeepSeek V4.1 Flash 1214

Use the **Windows or Linux x86-64 CUDA 13** archive containing `maya-ds4` and
`strata-poly`. The first build with Maya is `atomic-v0.1.66-r6`. For development
you can build from source below. Keep the whole extracted directory together.
The worker finds its bundled expert profile automatically. Weights are separate.

1. Choose one quantization. Linux testing covered [AD-MXFP4](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/AD-MXFP4)
   and [GSQ-RCO IQ1_M and IQ2_XXS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF).
   Keep every numbered shard of that quant together. For GSQ-RCO, allow about
   231.5 GB for IQ1_M or 249 GB for IQ2_XXS, plus about 9.5 GB for both optional
   companions. The two quants share some data. A fast local SSD matters when
   the working set exceeds RAM.
2. Use a Core build with the Maya adapter from [atomic-chat-core#174](https://github.com/AtomicBot-ai/atomic-chat-core/pull/174).
   Follow the [local staging instructions](https://github.com/AtomicBot-ai/atomic-chat-core/blob/f307ffa784835dfabeed1d1831b9e115a98f0fd1/docs/atomic-maya.md)
   to register a trusted archive, the first shard and any companion files in a
   fresh data folder. The adapter checks hashes and builds a local index over
   the GGUFs. Keep the files in place. The first verification reads all shards.
3. Start the model through Core. Core exposes the OpenAI-compatible API and
   talks to Maya over standard input and output. The native worker accepts
   `--pack` and token IDs. The Qwen4 `--model` examples use `strata-poly`.

A compatible manifest selects the worker by quantization. A local staging run
does not add models to the public Hub. Windows testing covered packaging, CUDA
loading and image decoding without model weights. This worker has no Metal build.

## Cache and drafting

The bundled [Project Maya](https://github.com/mw00/project-maya/tree/v1.2.16)
profile ranks commonly routed experts for initial GPU placement and read-ahead.
By default the OS caches file pages. To try a RAM cache of whole experts, pass
`--ssd-cache auto --ssd-preload off` to **Core**. This fills the cache on demand.
Preloading can add minutes to startup. Record time to readiness separately from
decode speed. DSpark uses an additional GGUF and competes with experts for VRAM.
Options that skip experts or reduce the router's top N can change answers.

On a Linux RTX 5090 (32 GB VRAM, about 60 GiB host RAM available to the instance),
one warmed 512-token prose request through Core measured 28.8 tokens/s with IQ1_M
and 20.3 with IQ2_XXS. These development runs used an 8192-token context, greedy
decoding, DSpark, the bundled profile and OS caching. The image projector was
loaded. The request contained text only. These are decode rates for one prompt,
excluding startup and prompt processing.

## Build the CUDA archive

The Atomic release workflow sets `STRATA_POLY_ONLY=1` and `ATOMIC_MAYA=1`.
The CUDA 13 packaging scripts then build both `strata-poly` and `maya-ds4`.
The entrypoint stays `strata-poly`. The two programs share the CUDA libraries.
CUDA archives also include Maya's `data/expert-profile-ds4.bin` next to the executable.
The worker uses these initial routing counts to place frequently used experts in VRAM
and read others ahead when the pack has no learned profile. Review the 40 × 384
uint32 layout in the archive check when upgrading Maya.
The Windows signing job checks both executables. CUDA 12 and Metal keep their existing builds.

The build needs Git, CMake, Ninja, a host C++ compiler, Python and CUDA 13 including
cuBLAS and the CUDA Profiler API headers. Use the release workflow's geometry arguments.
For a local Linux build on an RTX 5090, from the repository root run

```sh
export STRATA_POLY_ONLY=1 ATOMIC_MAYA=1 VARIANT=cuda13 ARCHS=120
export STRATA_CMAKE_EXTRA="-DSTRATA_GEOMETRY=flash_next -DSTRATA_GEOMETRY_FILE="
sh tools/packaging/build_cuda_linux.sh
python3 tools/packaging/atomic_release.py pack out-engine-cuda13/*/ linux-x86_64-cuda13 dist "$(git rev-parse HEAD)"
```

On Windows use the same environment variables in a Visual Studio x64 developer prompt
and run `python tools/packaging/build_cuda_windows.py cuda13`. The output is under
`out-engine-win-cuda13`. Omit ARCHS for the release architecture list.

`build.py` fetches Project Maya v1.2.16 and the full llama.cpp tree by commit.
An existing matching llama.cpp checkout can be supplied as `ATOMIC_MAYA_GGML`.
Both dependencies stay in the build tree unless an external path is specified.
The patch reads absolute GGUF paths with spaces, advertises DSpark readiness and
adds `--atomic-decode-image`. This mode reads one PNG or JPEG from stdin and writes
two little-endian 32-bit dimensions followed by RGB pixels. It uses the repository's
stb_image. Core owns the tokenizer, GGUF indexing, temporary image spans and HTTP.
No Python, Git, model catalog or model files ship inside the worker.

For a Maya update, review the patch, the ggml pin and the Core pack layout together.
Compare the tensor offsets, shapes, Engram hash data and vision tower with the
upstream conversion tools before qualifying a new quantization.
