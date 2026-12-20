# Atomic Engine

**Local LLM inference for the hardware you already own.**

Atomic Engine is an open-source inference engine by [AtomicBot](https://github.com/AtomicBot-ai), focused on making large mixture-of-experts (MoE) models practical on consumer hardware. Our primary target is a PC with **8 GB of VRAM and 16 GB of system RAM**, running a capable local model for coding, agents and everyday work.

Instead of requiring the entire model to fit on the GPU, Atomic Engine makes use of GPU memory, system RAM and SSD-backed weights. The goal is not just to load a large model, but to keep it responsive during real workloads, including long prompts and multi-turn conversations.

[Quick start](#quick-start) · [Auto 3](#qwen4-auto-3) · [DFlash2](#qwen4-dflash2) · [Benchmarks](#benchmarks) · [Models](#which-model-should-i-pick) · [Architecture](#how-does-it-work) · [Documentation](#documentation) · [Acknowledgments](#acknowledgments)

## What Atomic Engine focuses on

- **8 GB GPUs:** make large MoE models useful on ordinary gaming PCs and laptops, without a high-end workstation.
- **Memory-aware inference:** adaptive expert placement, CPU execution for non-resident experts, SSD-backed weights and memory-pressure handling.
- **Fast generation:** optimized CUDA and Metal execution paths, quantized weights and embedded multi-token prediction (MTP) where supported.
- **Long-context workloads:** efficient prompt processing, growing KV caches and conversation reuse where supported by the model/backend.
- **Local agents:** a local HTTP server with OpenAI- and Anthropic-compatible endpoints for integration with existing applications and coding tools.

The engine is under active development. Qwen4-35B-A3B is the primary integration and optimization target documented here. Support, speed and memory usage depend on the exact model, quantization, backend and machine; 8 GB VRAM is a design target, not a universal compatibility guarantee.

<a id="atomic-engine-quick-start"></a>
<a id="install"></a>

## Quick start

**DeepSeek V4.1 Flash 1214 on NVIDIA?** Use the [Maya setup guide](tools/maya/README.md).
The Qwen4 commands below use a different worker.

Clone this repository:

```sh
git clone https://github.com/AtomicBot-ai/atomic-engine.git
cd atomic-engine
```

Download both shards of a Qwen4-35B-A3B quant from the [AtomicChat MTP-v2 downloads](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF#mtp-v2-ggufs). Keep them in one directory and pass the `-00001-of-00002.gguf` file to `--model`. For an 8 GB GPU with 16 GB RAM, start with the smaller `AD-IQ2_XS`. The 8 GB laptop benchmarks below used the original single-file GGUFs. A fast SSD is recommended.

The examples below allow 32,768 input tokens plus 1,024 output tokens. The native worker's `--max-context` and the setup wrapper's `--context` both set the total token limit. Reduce it if your machine is short on memory.

### Qwen4 on CUDA with MTP

**Windows / Linux.** Install CMake 3.24 or newer, Ninja, an NVIDIA driver and a compatible CUDA Toolkit. On Windows, install Visual Studio 2022 Build Tools with Desktop development with C++ and use an x64 Developer PowerShell. On Linux, use a CUDA-compatible C++ compiler.

The default CUDA build includes the Qwen4 35B kernels alongside the other models. Build it from the repository root:

```sh
cmake -S engine -B build/qwen4-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON
cmake --build build/qwen4-cuda --target strata-poly -j 4
```

Put both GGUF shards in your `Models` directory under your home folder, or change the model path below. The same worker also accepts the original single-file GGUFs.

**Windows (PowerShell)**

```powershell
.\build\qwen4-cuda\strata-poly.exe --serve --model "$HOME\Models\Qwen4-35B-A3B-AD-IQ2_XS-PLE-00001-of-00002.gguf" --max-context 33792
```

**Linux**

```sh
./build/qwen4-cuda/strata-poly --serve --model "$HOME/Models/Qwen4-35B-A3B-AD-IQ2_XS-PLE-00001-of-00002.gguf" --max-context 33792
```

The CUDA worker detects the embedded MTP draft when available, chooses prompt batch sizes and adapts expert placement to memory pressure. Leave the expert RAM budget on Auto to start. Add `--no-draft` to disable MTP. See [CUDA settings](docs/QWEN4_POLY.md#automatic-cuda-settings) for manual controls.

**MTP-v2.** Atomic Engine r4 and newer choose the MTP input normalization from the embedded head when MTP is active. The known MTP-v2 head uses `pooled` across four streams. Older or unrecognized heads use `stream`. Check the `Qwen4 MTP hidden-input RMS` startup line. You can override the choice with `--mtp-hnorm stream` or `--mtp-hnorm pooled`.

**Automatic CUDA settings.** On compatible single-GPU Qwen4 text runs, both the native worker and new CUDA setup configurations use [BasinKV](docs/BASINKV_QSA.md). It stores the older context in INT8, uses QSA to select relevant history and uses Horizon for prompt processing. On supported CUDA VMM systems, adaptive VRAM lets experts use spare memory between prompt batches. Keep the memory reserve for other GPU work.

With the embedded MTP weights and device verification available, the worker chooses a window of up to four positions, looks for repeats of at least eight tokens and scores the first 131072 vocabulary entries for proposals. Look for `BasinKV MTP window=auto max=4 lookup=8 draft-vocab=131072` on stderr. The target checks proposals against its full vocabulary. No second download is needed for MTP.

Existing launch scripts keep explicit flags. Remove saved `--kv fp16`, `--window 2` and `--lookup 0` to allow automatic selection. To reproduce the earlier native KV configuration, use `--no-basinkv --kv fp16 --window 2 --lookup 0 --draft-vocab 0`. Use `--no-adaptive-vram` to disable borrowing. Changing attention or verification width can change the generated text.

<a id="qwen4-auto-3"></a>

### Qwen4 on CUDA with Auto 3

Use `--spec-auto` to let a single Qwen4 worker choose between native decoding, embedded MTP and an optional DFlash2 draft. Build the worker from this checkout using the [CUDA instructions above](#qwen4-on-cuda-with-mtp). The r7 release predates this option. Check that `strata-poly --help` lists `--spec-auto`.

These examples use the original single-file IQ2_XS model and a DFlash2 draft directory containing `model.safetensors`. To let Auto 3 choose between embedded MTP and native decoding, omit `--qwen4-dflash2` and its path. Replace the model path with the first shard if using a split GGUF.

**Windows (PowerShell)**

```powershell
.\build\qwen4-cuda\strata-poly.exe --serve --spec-auto --model "$HOME\Models\Qwen4-35B-A3B-AD-IQ2_XS.gguf" --qwen4-dflash2 "$HOME\Models\draft" --max-context 8448
```

**Linux**

```sh
./build/qwen4-cuda/strata-poly --serve --spec-auto --model "$HOME/Models/Qwen4-35B-A3B-AD-IQ2_XS.gguf" --qwen4-dflash2 "$HOME/Models/draft" --max-context 8448
```

`--serve` starts the native worker protocol. For one greedy request, replace `--serve` with `--tokens "@prompt.ids" --max-new 129 --temperature 0`. The file contains comma-separated token IDs. The 8,448-token context used here fits an 8,192-token prompt and a 129-token answer.

- Leave `--window` and `--kv` unset. On compatible CUDA devices, `auto-start version=3` reports the CPU threads, prompt batch, VRAM reserve and window limit. `--window auto3` sets a three-row cap and disables Auto 3 sizing.
- Auto 3 chooses how to read the Qwen4 embedding table (PLE) after placing the experts. Look for `auto-ple io=direct` or `auto-ple io=mmap` in the startup log. No extra flag is needed.
- Reuse the same calibration directory across launches. The default is the user cache. Set `--spec-auto-dir DIR` to isolate a run or `--spec-auto-dir -` to learn in memory only. Look for `loaded=1` on reuse.
- Use one device and one sequence. Omit `--dflash2-auto`, `--no-draft` and batch mode. Reused prefixes keep their KV format. See [Auto 3 settings](docs/QWEN4_POLY.md#auto-3-for-single-sequence-qwen4) for calibration, memory limits and diagnostics.

<a id="qwen4-dflash2"></a>

### Qwen4 with DFlash2

The following examples select DFlash2 directly for a single greedy text request. For the HTTP server, conversations, images or sampling, leave this manual mode off. MTP is the default CUDA choice when available. Compare both on your own prompts, since a longer draft helps only when enough consecutive tokens match.

1. Use Atomic Engine r4 or newer, or build the CUDA worker above. Check that `strata-poly --help` lists `--qwen4-dflash2`.
2. Use the main Qwen4 GGUF and download the separate [Gufo Q4_K_M DFlash2 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/main/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf) (about 240 MB). The example uses the first shard of AD-IQ3_S. To use the BF16 selector, download the [RadixArk Q4-K-Mixed drafter](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/resolve/bb40ef2c0b76d81df43724f2b0e3477badaee437/dflash2/dflash2-Qwen4-35B-A3B-Q4-K-Mixed.gguf) and set the draft path below to that file.
3. For plain text, install `regex` in your Python 3.10+ environment with `python -m pip install regex`. The helper reads the tokenizer from the main GGUF, formats one turn with reasoning off and decodes the answer. Inference runs in the native worker.

**Linux**

```sh
worker=./build/qwen4-cuda/strata-poly
model="$HOME/Models/Qwen4-35B-A3B-AD-IQ3_S-00001-of-00002.gguf"
draft="$HOME/Models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
prompt="Write a Python duration parser for inputs like 2h30m. Include two tests."

python tools/qwen4_prompt.py "$worker" "$model" "$prompt" --max-context 8192 --max-new 256 --qwen4-dflash2 "$draft"
python tools/qwen4_prompt.py "$worker" "$model" "$prompt" --max-context 8192 --max-new 256 --qwen4-mtp
```

**Windows (PowerShell)**

```powershell
$worker = ".\build\qwen4-cuda\strata-poly.exe"
$model = "$HOME\Models\Qwen4-35B-A3B-AD-IQ3_S-00001-of-00002.gguf"
$draft = "$HOME\Models\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
$promptText = "Write a Python duration parser for inputs like 2h30m. Include two tests."

python tools/qwen4_prompt.py $worker $model $promptText --max-context 8192 --max-new 256 --qwen4-dflash2 $draft
python tools/qwen4_prompt.py $worker $model $promptText --max-context 8192 --max-new 256 --qwen4-mtp
```

**Native token IDs.** If your application already formats Qwen4 input, save comma-separated token IDs in `prompt.ids`. The worker writes generated IDs to stdout and timing to stderr.

```sh
"$worker" --model "$model" --tokens @prompt.ids --max-context 8192 --max-new 256 --qwen4-dflash2 "$draft"
```

**Check the mode.** On CUDA with device BasinKV QSA, expect `DFlash2 window=adaptive max=8 lookup=8 draft-vocab=131072`. DFlash2 replaces embedded MTP for this request. Do not combine the two flags. Allow room in `--max-context` for both input and output.

* Omitting `--window` selects the adaptive policy. On device QSA this is `--window auto8` (also `--auto8`). Eight includes the known token and up to seven guesses. The worker adjusts how many to propose and verify using recent matches and measured costs.
* With native KV or Metal the automatic limit is four. Small prompt batches can lower the limit further. On Apple Silicon use the Metal executable built below and omit CUDA flags. Explicit `auto8` requires CUDA device QSA and room for eight rows.
* Use `--window auto4` for a smaller adaptive window, or `--window 4` for the previous fixed setting. Wider verification needs more memory. Branching stays opt-in.
* Use `--lookup 0` to disable copying repeated passages or `--draft-vocab 0` to score all proposal tokens. The target still verifies copied tokens. See [DFlash2 controls and limitations](docs/QWEN4_DFLASH2_TAPS.md#native-greedy-decoding).

### Qwen4 on Metal with MTP

**Apple Silicon.** Install the Xcode command line tools and CMake 3.24 or later. Extract [Apple's metal-cpp headers](https://developer.apple.com/metal/cpp/) to `~/metal-cpp`, so that `~/metal-cpp/Metal/Metal.hpp` exists.

<a id="build-on-the-mac"></a>

```sh
cmake -S engine/metal -B build/qwen4-metal \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_METAL_POLY=ON \
  -DMETAL_CPP_DIR="$HOME/metal-cpp"
cmake --build build/qwen4-metal --target strata-poly -j 6
```

Keep the checkout in place: the binary reads Metal shader sources at runtime.

<a id="start-the-engine"></a>

```sh
./build/qwen4-metal/strata-poly --serve --model "$HOME/Models/Qwen4-35B-A3B-AD-IQ2_XS.gguf" --max-context 33792 --qwen4-metal-fast --qwen4-mtp --window 2 --lookup 0
```

The fast Metal path uses incremental expert buffers and spin polling, which can increase CPU usage. MTP is explicitly enabled here; ordinary Metal setup defaults to no MTP. See [Qwen4 engine notes](docs/QWEN4_POLY.md) for memory behavior and options.

**Native worker protocol:** the `strata-poly` executable reads token IDs over stdin/stdout, not HTTP. Wait for `READY`, enter `GEN 8 temperature=0 42,43` and look for `DONE`. Enter `QUIT` to exit. For text prompts and API clients, use the HTTP setup below.

### Optional setup scripts and OpenAI API

The existing setup wrappers can build the Qwen4 worker from this checkout, download the model and tokenizer, and start the local HTTP server. Run them from the repository root.

**Windows · CUDA**

```powershell
.\START-HERE.bat --family qwen4-poly --model AD-IQ2_XS --context 33792 --yes
```

**Linux · CUDA**

```sh
./setup.sh --family qwen4-poly --model AD-IQ2_XS --context 33792 --yes
```

**macOS · Metal**

```sh
./setup.sh --qwen4-metal-fast --model AD-IQ2_XS --context 33792 --yes
```

Add `--gguf-dir /absolute/path/to/models` to reuse a local GGUF, or `--setup` to change saved settings. Use `--mtp off` to disable drafting or `--mtp on` to re-enable it. The CUDA shortcut `--qwen4-cuda-fast` selects the same Qwen4 family and requests embedded MTP unless explicitly disabled.

<a id="using-it"></a>

### Connect your client

The HTTP server listens on `127.0.0.1:8080` by default. Configure your client with the OpenAI-compatible base URL `http://127.0.0.1:8080/v1`. Query `/v1/models` to get the active model ID.

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-poly-ad-iq2_xs","messages":[{"role":"user","content":"What is 2 + 2?"}],"max_tokens":128,"temperature":0}'
```

On Windows, run `Invoke-RestMethod http://127.0.0.1:8080/v1/models` in another PowerShell to check the server. Anthropic-compatible clients can use `/v1/messages`; consult the [API documentation](docs/DETAILS.md#using-it) for other endpoints and client settings. Set an API key before exposing the server outside localhost.

<a id="how-fast-is-it"></a>
<a id="qwen4-on-windows-with-8-gb-vram-and-16-gb-ram"></a>
<a id="qwen4-cuda-results"></a>

## Benchmarks

<a id="auto-3-results"></a>

### Qwen4-35B-A3B IQ2_XS · r7 and Auto 3 on CUDA

[Production r7](https://github.com/AtomicBot-ai/atomic-engine/releases/tag/atomic-v0.1.66-r7) used embedded MTP. [Auto 3](#qwen4-auto-3) on `bbb9c2547` could also choose DFlash2 or native decoding. Each GPU ran the same three 8,192-token prompts three times per build, with 129 generated tokens per request. Rates use the combined decode time of all nine requests. The last column reads r7 → Auto 3.

| GPU | r7 (tok/s) | Auto 3 (tok/s) | Change | Runs ≥100 tok/s (out of 9) |
| --- | ---: | ---: | ---: | ---: |
| RTX 4070 Laptop 8 GB | 59.72 | 91.00 | +52.4% | 0 → 5 |
| RTX 4060 Ti 16 GB | 106.21 | 122.04 | +14.9% | 6 → 8 |
| RTX 4070 12 GB | 113.23 | 134.60 | +18.9% | 6 → 8 |
| RTX 3090 24 GB | 137.64 | 190.66 | +38.5% | 9 → 9 |

On the 4070 Laptop, faster generation saved 0.74 s per answer, while processing the 8,192-token prompt took 0.77 s longer. The two phases together took 7.31 s on r7 and 7.35 s on Auto 3.

These are single-request measurements from 17 December 2026. Auto 3 started with an empty timing profile on each machine. Both builds used the same target GGUF on each host. The Windows and Linux files have different MTP heads. Output tokens varied, and some prompts ran slower. See the [per-prompt results, startup times and all 72 runs](docs/bench-results/2026-12-17-qwen4-auto3/README.md).

### Qwen4-35B-A3B on 7 NVIDIA GPUs · Atomic Engine vs llama.cpp vs Strata

<img src="docs/bench-results/2026-12-05-qwen4-35b-7-nvidia/speed-chart.png" width="560" alt="Qwen4-35B-A3B decode speed on 7 NVIDIA GPUs: Atomic Engine, llama.cpp and Strata">

On the same 31 GB AD-IQ3_S file, Atomic Engine writes **2.6 to 3.1 times faster than llama.cpp** on the 8 GB and 12 GB cards and about 2 times faster on the 24 GB and 32 GB cards. Strata can't load that file, so it ran Unsloth UD-IQ3_XXS (28.7 GB).

**Test conditions:** engine revision [`d4e2ec90f`](https://github.com/AtomicBot-ai/atomic-engine/commit/d4e2ec90f87d777a64dcc22fd2f2c6f2330edfb8), llama.cpp v1.1.1 with default flags, the whole card for each engine, one warm request with 512 output tokens, temperature 0, thinking off. Decode is tokens per second after the first token, as each server reports it. See the [full report](docs/bench-results/2026-12-05-qwen4-35b-7-nvidia/README.md) for VRAM, llama.cpp with MTP and the exact commands. The [raw CSV](docs/bench-results/2026-12-05-qwen4-35b-7-nvidia/results.csv) has one row per card and engine with file hashes. The card folders next to it hold the raw logs with every streamed token.

### Qwen4-35B-A3B · NVIDIA CUDA

**62.8 tokens/s on an RTX 4070 Laptop with 8 GB VRAM and 16 GB system RAM** with IQ2_XS after a 2K-token prompt; 58.5 tokens/s after a 32K-token prompt. Higher-precision variants also ran on the same laptop.

Each pair shows results for **2K / 32K input tokens**, with embedded MTP enabled and automatic expert placement. The two laptops were tested separately on Windows.

| Hardware | AtomicChat quantization | Decode (tok/s) | TTFT (s) |
| --- | --- | ---: | ---: |
| RTX 4070 Laptop · 8 GB VRAM · 16 GB RAM | IQ2_XS | **62.8 / 58.5** | 2.54 / 31.85 |
| RTX 4070 Laptop · 8 GB VRAM · 16 GB RAM | IQ3_S | 39.7 / 37.6 | 3.24 / 27.80 |
| RTX 4070 Laptop · 8 GB VRAM · 16 GB RAM | Q4_K_M-Compact | 31.4 / 27.1 | 4.32 / 29.16 |
| RTX 5090 Laptop · 24 GB VRAM · 32 GB RAM | IQ2_XS | 158.6 / 154.6 | 1.72 / 11.53 |
| RTX 5090 Laptop · 24 GB VRAM · 32 GB RAM | IQ3_S | 151.6 / 156.5 | 1.37 / 9.29 |
| RTX 5090 Laptop · 24 GB VRAM · 32 GB RAM | Q4_K_M-Compact | 142.8 / 121.5 | 1.64 / 10.54 |

**Test conditions:** engine revision [`3ecf0da55`](https://github.com/AtomicBot-ai/atomic-engine/commit/3ecf0da554f430bd4014f8d2689ce8c9993c4f30), one native-worker observation per setting, 128 greedy output tokens, no prompt-prefix reuse. TTFT is time to first token, excluding model loading and tokenization. Decode measures the intervals after the first token. File-cache state, available memory, MTP acceptance and generated tokens can affect the measurements. These are not end-to-end agent benchmarks or equivalent-quality comparisons.

Live VRAM-reserve changes were also tested: the worker shrank and restored expert slots without a process restart. See the [full CUDA report](docs/QWEN4_POLY.md#cuda-auto-measurements) and [raw CSV](docs/qwen4-cuda-auto.csv) for the comparison with the previous build, memory samples, output hashes and limitations.

### Qwen4-35B-A3B · Apple Silicon Metal

A separate optimized Metal run on an **M4 Max with 48 GB unified memory**, using AtomicChat IQ3_S and embedded MTP:

| Input tokens | Prefill (tok/s) | TTFT (s) | Decode (tok/s) |
| ---: | ---: | ---: | ---: |
| 2,048 | 1,035 | 1.979 | 108.88 |
| 32,768 | 984 | 33.330 | 106.27 |

These are one-request observations with 128 generated tokens; both outputs matched the earlier `0ff479204` build in this test. They were collected in a separate experiment, not as a controlled comparison with the CUDA table. See [Metal optimization results](docs/QWEN4_POLY.md#metal-prompt-and-decode-changes-after-0ff479204) and [raw Metal data](docs/qwen4-metal-optimized.csv).

Our focus is sustained throughput, TTFT and memory behavior on real consumer hardware. Short synthetic tests are useful engineering evidence, but they do not establish agent-task success rates, production stability or performance across all GPUs.

## Which model should I pick?

| Qwen4-35B-A3B file | Download size | Guidance |
| --- | ---: | --- |
| `AD-IQ2_XS` | 24.23 GB | Start here for 8 GB VRAM / 16 GB RAM |
| `AD-IQ3_S` | 31.09 GB | Tested on both CUDA laptops and M4 Max |
| `AD-Q4_K_M-Compact` | 36.02 GB | Tested on both CUDA laptops; a larger quantized variant |

The catalog also includes IQ4_XS, Q4_K_M, Q5_K_M, Q6_K and Q8_0. Their presence in the catalog is not proof of equivalent runtime validation. Qwen4 support through the `qwen4-poly` family is currently **experimental, text-only, single-device CUDA or Metal, and one request at a time**. The one-shot CLI also supports a separate DFlash2 drafter. For a community-tested HIP source build on a Windows RX 6700 XT, see the [model guide](docs/models/qwen4.md#windows-rx-6700-xt). See also the [engine notes](docs/QWEN4_POLY.md).

### Model coverage by backend

The stable [Atomic Engine release](https://github.com/AtomicBot-ai/atomic-engine/releases/latest) packages the native `strata-poly` worker for Apple Silicon Metal and NVIDIA CUDA 13 on Windows and Linux. The CUDA build includes the general model kernels and the Qwen4 35B kernels. The table links the model guides and the available Metal evidence. Measurements refer to the hardware, weights and revision in each report.

**DeepSeek V4.1 Flash 1214** runs through a second worker, `maya-ds4`, in the
Windows and Linux x86-64 CUDA 13 build starting with `atomic-v0.1.66-r6`. The
archive includes the initial expert profile. Atomic Chat Core checks the model
against a compatible manifest and handles the chat API, tools, optional DSpark
drafting and PNG/JPEG input. See [tested GGUFs and setup](tools/maya/README.md).
The [V4 Flash guide](docs/models/deepseek.md) covers the earlier model.

| Model | Apple Silicon Metal evidence |
| --- | --- |
| [Qwen4-35B-A3B](docs/models/qwen4.md) | AtomicChat AD-IQ3_S on M4 Max 48 GB. [Measurements](#qwen4-35b-a3b--apple-silicon-metal) |
| [Qwen3.6-35B-A3B](docs/models/qwen36.md) | UD-Q2_K_XL on M5 Ultra. [Prompt and decode measurements](docs/MAC.md#model-coverage) |
| [LFM2.5-24B-A2B](docs/models/lfm25.md) | UD-Q3_K_XL on M5 Ultra. [Real-weight smoke test](docs/MAC.md#lfm25-real-weight-smoke-test) |
| [Inkling 2 Mini](docs/models/inkling.md) | UD-Q3_K_XL on M5 Ultra 256 GB with and without a DSpark draft. [Results](docs/models/inkling.md) |
| [GLM 5.3 Flash](docs/models/glm.md), [DeepSeek V4 Flash](docs/models/deepseek.md) | Listed in the Metal installer. Full-weight Mac validation is pending. |
| [Ornith 1.5 35B-A3B](docs/models/ornith.md), [Tiel Coder 35B-A3B](docs/models/tiel.md) | Listed in the Metal installer. Full-weight Mac validation is pending. |
| [Gemma 4 26B-A4B](docs/models/gemma4.md), [MiniCPM-V 4.7 35B-A3B](docs/models/minicpmv.md) | Metal includes image projector support. Full-weight Mac validation is pending. |

The native catalog also includes [Flint 40B-A2.5B](docs/models/flint.md), [Clover-35B-A3B-Preview](docs/models/clover.md), [Groot 19B-A3B 261023](docs/models/groot.md), [Kolibri 1](docs/models/kolibri.md) and [Ornith 1.5 122B](docs/ORNITH.md). Consult each guide for its GGUFs, hardware requirements and validation. The separate upstream workers serve [Qwen3.8-Flash-Next](docs/models/qwen38.md) and [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18).

Atomic Chat's Hub lists the documented native models for discovery. Its **Run with Atomic Engine** action is available for three AtomicChat Qwen4 files and two Qwen4 Uncensored files (AD-IQ2_XS and AD-IQ3_S). The [Atomic Chat manifest](https://github.com/AtomicBot-ai/atomic-chat-conf/blob/main/backends/atomic-engine-manifest.json) specifies the files for each platform.

<a id="how-much-ram-it-keeps"></a>

## What you need

- **NVIDIA:** the primary development target is a single 8 GB CUDA GPU. The Qwen4 measurements above are from RTX 4070 Laptop and RTX 5090 Laptop on Windows. The source-build instructions also cover Linux; do not assume Windows timings carry over to Linux or other GPU generations.
- **Apple Silicon:** Qwen4 Metal measurements are available on an M4 Max with 48 GB of unified memory. Memory-fit and speed on smaller Macs depend on the model and context.
- **Storage:** enough SSD space for the GGUF, build and temporary files. File size is not the same as resident RAM usage. Available memory and SSD speed matter when weights cannot stay resident.
- **Other backends:** see the inherited [AMD HIP](docs/AMD_HIP.md), [Intel Arc](docs/INTEL_ARC.md), [older GPU](docs/OLDER_GPUS.md) and [multi-GPU](docs/MULTI_GPU.md) guides for model-specific support and experimental paths.

## How does it work?

MoE models activate only a subset of experts for each token. Atomic Engine uses that property to distribute model execution and weight storage across the available memory tiers instead of treating GPU VRAM as the only usable memory.

```mermaid
flowchart TD
    A[Local application or coding agent] --> B[HTTP API and tokenizer]
    B --> C[Native inference worker]
    C --> D[Model execution and MTP verification]
    D --> E[Expert routing and memory budget]
    E --> F[GPU-resident experts and kernels]
    E --> G[CPU experts in system RAM]
    H[SSD-backed GGUF weights] --> G
    H --> F
    D <--> I[KV cache and conversation state]
```

GPU-resident experts are preferred. When the model does not fit, CPU execution and file-backed expert weights provide a fallback. Automatic placement can resize the GPU cache under memory pressure; the exact policy depends on the backend. On supported Qwen4 files, the embedded MTP layer proposes a token for the main model to verify. No separate draft-model download is needed.

See [Qwen4 technical notes](docs/QWEN4_POLY.md), [engine internals](docs/BACKENDS.md) and [model architectures](docs/HOW_IT_WORKS_MODELS.md) for the actual implementation details. The diagram is a simplified view, not a claim that every model uses identical execution and cache policies.

## Documentation

| Topic | Guide |
| --- | --- |
| DeepSeek V4.1 Flash 1214, CUDA 13 and expert caching | [Maya worker](tools/maya/README.md) |
| Qwen4 runtime, options and measurements | [QWEN4_POLY.md](docs/QWEN4_POLY.md) |
| Installation and source builds | [Installation](docs/INSTALL.md) · [Source builds](docs/SOURCE_INSTALL.md) |
| Model formats and quantization | [QUANTS.md](docs/QUANTS.md) |
| API and client integration | [DETAILS.md](docs/DETAILS.md) · [Integration handoff](docs/DEVELOPER_INTEGRATION_HANDOFF.md) |
| Benchmarks and methodology | [Community benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [Benchmark protocol](docs/BENCHMARK_PROTOCOL.md) |
| Architecture and memory management | [BACKENDS.md](docs/BACKENDS.md) · [HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) |
| Troubleshooting | [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) |
| Privacy and network settings | [SAFETY.md](docs/SAFETY.md) |

Some guides and translated READMEs retain upstream branding, commands and release references. For testing Atomic Engine, use this repository's checkout and the native build commands above, rather than installing a binary from another project's release feed.

<a id="something-went-wrong"></a>

## Contributing

Performance and compatibility reports are welcome, especially from 8 GB GPUs with 16–32 GB system RAM. Include the commit, OS, GPU, VRAM and system RAM, model and quantization, prompt length, output length, MTP settings and observed behavior. Keep failures and raw measurements alongside successful runs.

Open an [issue](https://github.com/AtomicBot-ai/atomic-engine/issues) or a [pull request](https://github.com/AtomicBot-ai/atomic-engine/pulls) in this repository. See the [contribution guidelines](.github/CONTRIBUTING.md) for validation and benchmark-report requirements. Remove private prompts, credentials and other sensitive information from logs before sharing.

## Acknowledgments

Atomic Engine would not be possible without the open-source work that came before it. We are especially grateful to two projects that laid the foundation for this engine.

### Special thanks to PolyStrata

A huge thank you to **[VecSzn](https://github.com/VecSzn) and the [PolyStrata](https://github.com/simplexai-labs/PolyStrata) contributors**. Atomic Engine is a fork of PolyStrata, and its multi-model inference runtime is the foundation of our work. Their engineering made running large MoE models on consumer hardware far more accessible. We deeply appreciate both the technical achievements of the project and the decision to share that work with the open-source community.

### Special thanks to Strata

A huge thank you to **[Niko1221](https://github.com/Niko1221) and the [Strata](https://github.com/Niko1221/Strata) contributors** for building the original inference engine that PolyStrata and, in turn, Atomic Engine build upon. Strata's work on efficient inference across GPU and system memory, together with its Qwen engine, installer, server and web interface, provides an important part of the foundation we inherit today.

We have enormous respect for both projects and their contributors. Thank you for making this work possible and for pushing the boundaries of local LLM inference.

## Credits and license

Atomic Engine is developed by [AtomicBot](https://github.com/AtomicBot-ai), building on the work of PolyStrata and Strata. The runtime also uses parts of [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). We thank its maintainers and contributors for their foundational work on local model inference and quantization.

Thanks to the [Extensa contributors](https://github.com/dialectmaterial/extensa/tree/fd80c0393bd8c1a0768f5ecacaa1e640eb483474). We studied their Qwen4 implementation when designing our experiments on expert cache warm-up, swap budgets and separate DFlash2 proposal and verification windows.

The Qwen4 model is by the Qwen team; the GGUFs used in the Qwen4 benchmarks are distributed by [AtomicChat](https://huggingface.co/collections/AtomicChat/qwen-4-35b-a3b). The inherited model integrations also build on the work of the Qwen team, Liquid AI, Google, DeepSeek, Recursive, Thinking Machines, GrootTeam, Aleph Alpha, DiffuSpace, ornith-ai, OpenBMB, Tencent, and model quantizers and contributors including ISTA-DASLab, UkisAI, neuralll, Unsloth, patrickbdevaney, bartowski, Hob-forge, maternion, IsValorum, mudler, peculiar-ragdoll and iMilnb.

See [upstream engine credits](docs/HOW_IT_WORKS.md#credits), [detailed credits and licenses](docs/DETAILS.md#credits-and-licenses), the linked model guides and the [previous README's full model credits](https://github.com/AtomicBot-ai/atomic-engine/blob/d4e2ec90f87d777a64dcc22fd2f2c6f2330edfb8/README.md#credits-and-license) for attribution and original measurements.

The repository is distributed under the [MIT License](LICENSE), with existing upstream copyright notices preserved. Some third-party components have their own licenses; model weights are distributed separately and are subject to their respective licenses. See [license details](docs/HOW_IT_WORKS.md#license).
