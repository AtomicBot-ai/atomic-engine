# Muse Glimmer 1.5 Auto on Metal and CUDA

This release candidate runs one text request at a time. The package includes
the worker and the small selectors. Get the model files separately from the
[AtomicChat GGUF release](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/tree/be525b363f07782fd30093f0cae6fe6dae9cee9d).
Keep the original file names. Put the files in a folder named `models`
beside the executable or use `--models PATH`. No model is downloaded at startup.

For a source build, download the [RC1 selectors and draft vocabulary](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/tree/2c196a1998a5cc4555840d64655386d1014014ea/muse-assets).
Put `selector.bin` and `vocab.bin` on Metal or `muse-rep.bin` on CUDA in
the `muse-assets` directory beside the worker. The packaging helper checks
their SHA-256 hashes.

| Package | Model | Tested hardware and runtime |
| --- | --- | --- |
| macOS arm64 | `Muse-Glimmer-1.5-30B-IQ4_XS.gguf`, optional `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` | M4 Max, 48 GiB. Built for macOS 15 or newer |
| Windows x64 | `Muse-Glimmer-1.5-30B-GSQ-RCO-7460M-IQ2_XXS_XS.gguf` | RTX 4070 Laptop 8 GiB, SM 89, CUDA 13.1, Microsoft Visual C++ x64 runtime |
| Linux x64 | Same GSQ-RCO file as Windows | RTX 3070 8 GiB, SM 86, Ubuntu 22.04, CUDA 12.8 |

The CUDA archives require the NVIDIA driver and matching CUDA runtime and
cuBLAS libraries on the library search path. Windows also needs cuBLAS in
PATH. The packages are local candidates without installer signatures.
The Metal worker needs the entire adjacent `metal` directory.

## Quick start

Extract the directory. Use Python 3.11 or 3.12 in a virtual environment.
Run these commands from that directory. Use `python3` if required.

```sh
python -m pip install -r terminal/requirements.txt
python tools/muse_auto.py --models ./models --check-models --show
python tools/muse_auto.py --models ./models --prompt "What is 23 times 17?"
python tools/muse_auto.py --models ./models --api 8080
```

The API listens on 127.0.0.1. Use `POST /v1/chat/completions` with model
`muse-glimmer-1.5` and temperature 0. Stop it with Ctrl+C. The API extracts
the tokenizer into a temporary directory for this session. Tools and JSON
schemas are rejected. Images and parallel generation are outside this release.
Keep the same history when switching modes. Restart with `--no-draft` for
ordinary single-token decoding. To stop using this package, exit it and
start the previous worker. No global installation is replaced.

Without Python, start a worker that reads token IDs on stdin with
`strata-poly --serve --auto --model FILE --eos-ids 200008,200001`.
Use the full path to the executable. Select another asset directory with
`--muse-assets DIR`. On Windows the executable is `strata-poly.exe`.
The launcher accepts `--context N`, the native worker `--max-context N`.
The default server context is 4096 including prompt and reply.

## How Auto chooses

* Metal looks for the matching DFlash2 file beside IQ4_XS. If available
  memory allows, it uses window 8, split IQ4 kernels, shared input,
  vectorized attention and the draft fragment kernels. The selector picks
  seven nodes. A list of 70,659 draft IDs is augmented with recent history.
  Muse verifies against the full vocabulary. Without the vocabulary file
  the draft head uses the full vocabulary. Without the selector it uses
  linear draft verification. Without the assistant it uses the target alone.
* CUDA enables the packed, fully resident GSQ-RCO profile on the two
  tested devices when both geometry and free memory permit. The CPU
  scores repeated continuations with the 1,601-parameter selector. Muse
  verifies up to three proposals. If the selector is unavailable the worker
  uses the longest match. Greedy requests without grammar or full-logit
  consumers can use this tree. Other decoding settings have no speed claim.
* Windows checks physical VRAM on the same PCI device and the CUDA process
  budget separately. At 4K the Legion used a prompt batch of 8 and had a
  minimum sample of 770 MiB free, only 2 MiB above the physical floor.
  CUDA reported 128 MiB available at exit. Other GPU workloads can prevent
  this placement. At 1280 the planner can instead use 32 rows. A different
  batch can change both prompt latency and generated tokens.
* When the resident profile is unavailable, CUDA uses the existing memory
  planner. It can place feed-forward layers on the host, which costs speed.
  Explicit placement requirements can prevent startup. Auto does not truncate
  requests to make a profile fit. It does not retry a partially generated
  response after an allocation failure.

## Scope of the measurements

RC1 used greedy text generation, one request at a time and a 4,096-token
context. Rates divide all output tokens after the first token of each reply
by total decode time. They exclude loading, warm-up and prompt processing.
The workloads and quantizations differ between devices.

| Device | Quantization | Workload | Decode tokens/s |
| --- | --- | --- | --- |
| M4 Max, 48 GiB | IQ4_XS + DFlash2 Q4_0 | Ten prompts repeated eight times, 128 shared prefix tokens | 101.65 first round after warm-up, 81.06 overall, 62.06 last round |
| RTX 3070, 8 GiB, Linux | GSQ-RCO 7460M (IQ2_XXS_XS), no drafter | Ten short requests and two 1,024-token replies | 54.80 overall |
| RTX 4070 Laptop, 8 GiB, Windows | GSQ-RCO 7460M (IQ2_XXS_XS), no drafter | Two 128-token replies, prompt batch 8 | 35.08 with Auto, 26.58 with `--no-draft` |

On Metal the worker used `--prompt-cache-every 128 --conversation-cache-mib 0`.
The GPU clock fell from 1,543 to 900 MHz across the eight rounds. Another
run with background GPU activity averaged 74.58 tokens/s. Each run matched
all 8,816 output IDs and 80 stop reasons from the earlier Metal benchmark.
The local API returned 391 for 23 times 17 and rejected JSON mode.

On Linux all 3,197 output IDs matched the single-token reference at prompt
batch 32. On Windows both stop reasons and 256 IDs matched single-token
decoding at batch 8. Both replies differed from the previous batch 32 run.
Both CUDA workers also processed a 1,490-token input. Full-context parity,
a full quality run and long-term stability remain unverified.

## Rebuild and advanced Metal options

For a portable Metal build pass `-DSTRATA_POLY_BUNDLED_SHADERS=ON` and
ship the Metal sources beside the executable. For development the default
continues to use the checkout. For CUDA build `strata-poly` with
`STRATA_ENABLE_CUDA=ON`, `STRATA_BUILD_POLY=ON` and the intended SM.
Keep experimental assets outside source control. Use the packaging helper
`tools/packaging/muse_candidate.py` with the built worker and the separate
asset directory. The following commands describe the source checkout.

### Run one prompt on Apple Silicon

Use the Metal build prerequisites in [the Mac guide](MAC.md). Set `METAL_CPP_DIR`
to the directory containing `Metal/Metal.hpp` and `MODELS` to the directory containing the files.
Use Python with the Terminal's Jinja2 and regex packages.

```sh
cmake -S engine/metal -B build/muse -DCMAKE_BUILD_TYPE=Release \
  -DMETAL_CPP_DIR="$METAL_CPP_DIR" -DSTRATA_METAL_ENGINE=ON -DSTRATA_METAL_POLY=ON
cmake --build build/muse --target strata-poly -j 4
target="$MODELS/Muse-Glimmer-1.5-30B-IQ4_XS.gguf"
draft="$MODELS/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
python3 tools/muse_prompt.py build/muse/strata-poly "$target" "What is 23 times 17?"
python3 tools/muse_prompt.py build/muse/strata-poly "$target" "What is 23 times 17?" --draft-model "$draft"
```

The helper renders the GGUF chat template and prints the final message to the user.
It uses greedy decoding, low reasoning effort, a 4,096-token context and up to 256
new tokens. Increase `--max-new` if the model runs out of space before it answers.

### What the Metal engine does

The text model has a dense feed-forward network. It uses local attention with
rotary positions and global attention without rotation. Both share the engine's
existing FP16 cache implementation for models with sliding windows.

With `--draft-model`, the worker sends the inputs to layers 2, 14, 26, 38 and 50
(zero-based) to the assistant. The assistant reads both selector tables directly
in Q4_0. The main model verifies the proposed tokens in order. The Metal attention
kernel supports four query heads per draft KV head and up to 32 queries per group.
This limits `--window` to 2 through 8, including the known first token. The assistant
file describes a full block of 16. Passing a smaller window can change its guesses.

This path covers single-sequence text. Images, tools, structured output, concurrent
requests, restored sessions and other Metal devices are outside its validation scope.
Treat the 1M context in the model metadata as a training limit. It does not describe
the amount of memory available on a Mac.

### Start the fixed Metal worker

The IQ4_XS preset uses a 4,096-token context, FP16 KV, one sequence, an
eight-position window and greedy decoding. Use it with the two GGUFs listed
above and a separate directory of Muse tree assets. The worker reads token IDs
on stdin, writes its response on stdout and does not open a network port.

```sh
python3 tools/muse_metal.py --worker build/muse/strata-poly --models "$MODELS" --assets "$ASSETS"
```

The asset directory contains the trained seven-node selector `selector.bin`
(MUSETR01, 1,634 FP32 parameters) and `vocab.bin` (70,659 little-endian int32
IDs). Keep these files separate from the engine and the GGUFs. To reconstruct
the vocabulary in an empty destination, use
`python3 tools/muse_vocab.py "$target" "$ASSETS/vocab.bin"`.
The launcher checks both asset hashes and the GGUF sizes. It fails on incompatible
assets. If the selector is unavailable, use the single-prompt helper above.

Send only greedy requests, for example `GEN 128 temperature=0 1,2,3`,
replacing the last field with the tokenized prompt. The worker adds up to 4,096
positions of current history to the draft vocabulary. It converts the top 16
candidates back to original token IDs before building the tree. The target
scores the full vocabulary. This preset leaves prompt caching at its usual
settings. Add `--show` to inspect the command without loading weights.

To disable the reduced vocabulary, send `QUIT` and restart with
`--full-vocab`. Supply the history again after restart. To switch off the tree
too, launch the original worker directly without the preset environment.
