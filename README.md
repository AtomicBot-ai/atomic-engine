<h1 align="center" id="atomic-engine">
  <img src="docs/media/atomic-engine.svg" width="100%" alt="atomic-engine — Local inference on consumer hardware">
</h1>

<p align="center">
  <a href="https://github.com/AtomicBot-ai/Atomic-Chat"><img src="docs/media/try-atomic-chat.svg" width="316" alt="Try in Atomic Chat"></a>
</p>

<p align="center">
  <a href="https://github.com/AtomicBot-ai/atomic-engine/releases/latest"><img src="docs/media/badge-releases.svg" alt="Releases" height="30"></a>
  <a href="docs/QWEN4_NATIVE.md#cuda"><img src="docs/media/badge-cuda.svg" alt="NVIDIA CUDA" height="30"></a>
  <a href="docs/QWEN4_NATIVE.md#metal"><img src="docs/media/badge-metal.svg" alt="Apple Metal" height="30"></a>
  <a href="LICENSE"><img src="docs/media/badge-license.svg" alt="MIT License" height="30"></a>
</p>

<p align="center">
  <strong><a href="#quick-start">Quick start</a></strong> ·
  <a href="#connect-your-client">Connect an app</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#models">Models</a> ·
  <a href="docs/QWEN4_NATIVE.md">Native worker</a>
</p>

**atomic-engine** uses GPU memory, system RAM and SSD storage to run large mixture-of-experts models locally. Connect chat apps and coding agents through OpenAI- and Anthropic-compatible APIs.

**New in r21** · [Automatic RAM and VRAM management](#automatic-memory-management) · [Faster Qwen4 on CUDA](#qwen4-on-an-8-gb-laptop-gpu) · [DeepSeek V4.1 Flash with MICRO and DSpark](#deepseek-v41-flash-1214)

<a id="qwen4-cuda-results"></a>
<a id="qwen4-35b-a3b--nvidia-cuda"></a>
<a id="qwen4-35b-a3b--apple-silicon-metal"></a>

## A 35B model on a laptop with 8 GB of VRAM

On an RTX 4070 laptop with **8 GB of VRAM and 16 GB of RAM**, Qwen4-35B-A3B generated **62.8 tokens per second (TPS)** after a 2K prompt and **58.5 TPS** after 32K.

| Hardware | Qwen4 file | TPS after 2K input | TPS after 32K input |
| --- | --- | ---: | ---: |
| RTX 4070 Laptop · 8 GB VRAM · 16 GB RAM | AD-IQ2_XS | **62.8** | **58.5** |
| RTX 5090 Laptop · 24 GB VRAM · 32 GB RAM | AD-IQ2_XS | **158.6** | **154.6** |
| M4 Max · 48 GB unified memory | AD-IQ3_S | **108.9** | **106.3** |

These earlier measurements show what fits on each machine. Each rate covers generation of one 128-token reply with embedded multi-token prediction (MTP). The [Windows CUDA test](docs/QWEN4_POLY.md#cuda-auto-measurements) (`3ecf0da55`) used repeated text without prefix reuse. The [Metal test](docs/QWEN4_POLY.md#metal-prompt-and-decode-changes-after-0ff479204) used a different file and build. The [newer Qwen4 comparison](#qwen4-on-an-8-gb-laptop-gpu) used a laptop with 64 GB of RAM.

<a id="atomic-engine-quick-start"></a>
<a id="install"></a>
<a id="optional-setup-scripts-and-openai-api"></a>
<a id="qwen4-on-windows-with-8-gb-vram-and-16-gb-ram"></a>

## Quick start

Start a local HTTP server with **Qwen4-35B-A3B**. The experimental `qwen4-poly` setup handles text on one device, one request at a time. Use separate instructions for [NemoChonk Nano 95B](docs/NEMOCHONK.md) and [DeepSeek V4.1 Flash 1214](docs/models/ds41-r2.md).

<a id="what-you-need"></a>
<a id="how-much-ram-it-keeps"></a>

### 1. Prepare your machine

Use Git and Python 3.10+ with `venv`. Allow **24.23 GB on a fast SSD** for the model, plus space for dependencies and the build. With limited RAM, SSD speed matters because the engine may read weights again while answering.

| Platform | Build tools |
| --- | --- |
| Windows · NVIDIA | NVIDIA driver, CUDA Toolkit and Visual Studio 2022 Build Tools with **Desktop development with C++** |
| Linux · NVIDIA | NVIDIA driver, CUDA Toolkit and a compatible C++ compiler |
| Apple Silicon · macOS 15+ | Xcode Command Line Tools (`xcode-select --install`). Setup fetches Apple's Metal headers. |

### 2. Start the server

```sh
git clone https://github.com/AtomicBot-ai/atomic-engine.git
cd atomic-engine
```

Run the command for your platform. Setup builds the worker, downloads the model and tokenizer, then starts the server. Here `--yes` accepts the defaults and memory warnings for the selected model.

**Windows · PowerShell**

```powershell
.\START-HERE.bat --family qwen4-poly --model AD-IQ2_XS --context 8192 --yes
```

**Linux · NVIDIA**

```sh
./setup.sh --family qwen4-poly --model AD-IQ2_XS --context 8192 --yes
```

**macOS · Apple Silicon**

```sh
./setup.sh --qwen4-metal-fast --model AD-IQ2_XS --context 8192 --yes
```

The 8,192 tokens cover the prompt, chat history and reply together. To try a 32,768-token prompt with room for 1,024 output tokens, stop the server and rerun setup with `--setup` and `--context 33792`. Longer contexts use more memory.

Already have the original single-file GGUF? Add `--gguf-dir /absolute/path/to/models` and keep the original filename. For split MTP-v2 files, follow the [native worker guide](docs/QWEN4_NATIVE.md#choose-the-weights).

### 3. Get your first answer

Keep the server running. Open [server health](http://127.0.0.1:8080/health) and check for `"loaded": true`. The [Monitor](http://127.0.0.1:8080/) shows server activity. It has no chat box. To ask a question, run one of these examples in a second terminal.

**Linux and macOS**

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b-poly-ad-iq2_xs",
    "messages": [{"role": "user", "content": "What is 2 + 2? Reply with just the number."}],
    "reasoning_effort": "none",
    "max_tokens": 64,
    "temperature": 0
  }'
```

<details>
<summary>Windows PowerShell</summary>

```powershell
$base = "http://127.0.0.1:8080"
$body = @{
    model = (Invoke-RestMethod "$base/health").model
    messages = @(@{ role = "user"; content = "What is 2 + 2? Reply with just the number." })
    reasoning_effort = "none"
    max_tokens = 64
    temperature = 0
} | ConvertTo-Json -Depth 5
(Invoke-RestMethod "$base/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body).choices[0].message.content
```

</details>

Look for `4` in `choices[0].message.content`. PowerShell prints the answer directly. The curl example uses the quick start's model ID. If you chose another file, copy its ID from [the model list](http://127.0.0.1:8080/v1/models).

<a id="using-it"></a>

## Connect your client

| Client | Base URL | Endpoint |
| --- | --- | --- |
| OpenAI Chat Completions | `http://127.0.0.1:8080/v1` | `POST /v1/chat/completions` |
| [Codex CLI and OpenAI Responses](docs/DETAILS.md#the-responses-api-and-codex-cli) | `http://127.0.0.1:8080/v1` | `POST /v1/responses` |
| [Claude Code and Anthropic Messages](docs/DETAILS.md#connecting-apps) | `http://127.0.0.1:8080` | `POST /v1/messages` |

Keep the server on localhost unless you configure `--api-key`. The Responses API is stateless, so send the full conversation with each request. See [API settings](docs/DETAILS.md#using-it) and [network access](docs/SAFETY.md).

In [Atomic Chat](https://atomic.chat/), select **atomic-engine** for a supported model. Check the [platform manifest](https://github.com/AtomicBot-ai/atomic-chat-conf/blob/main/backends/atomic-engine-manifest.json) for the exact models and builds available in the app.

<a id="how-fast-is-it"></a>

## Benchmarks

[Qwen4 Auto](#qwen4-on-an-8-gb-laptop-gpu) · [DeepSeek and MICRO](#deepseek-v41-flash-1214) · [Qwen4 vs. llama.cpp](#qwen4-on-five-nvidia-systems) · [Muse Glimmer](#muse-glimmer-15-on-eight-devices) · [Nano 95B](#nemochonk-nano-95b-on-seven-nvidia-gpus) · [Auto 3](#auto-3-results)

### Qwen4 on an 8 GB laptop GPU

**22.4% less time to read the prompt. 13.5% faster generation.** On an RTX 4070 Laptop, the updated CUDA Auto profile reused prompt buffers to fit 1,275 additional expert slots in VRAM.

<img src="docs/media/qwen4-auto.svg" width="100%" alt="Qwen4 AD-IQ2_XS on an RTX 4070 Laptop. Median time to read 3,135 tokens fell from 1,648 to 1,278 ms. Generation rose from 77.12 to 87.49 tokens per second.">

Both development builds ran on Windows 11 with a Core i7-14700HX, 64 GB RAM, embedded MTP and `--auto --lock-experts`. [Auto settings and timings](docs/bench-results/2026-12-30-r21/README.md#qwen4)

### DeepSeek V4.1 Flash 1214

**Up to 48.7% faster generation with MICRO B40.** DSpark proposes tokens. MICRO predicts which expert computations the model can skip while reading the prompt and verifying those tokens.

<img src="docs/media/deepseek-micro.svg" width="100%" alt="DeepSeek V4.1 Flash IQ2_XXS with DSpark on Linux CUDA. Compared with all six experts, MICRO B40 raised generation from 31.22 to 46.41 tokens per second on the RTX 5090 and from 24.19 to 35.17 on the RTX 4090.">

In a separate RTX 5090 test, dynamic expert caching pushed B40 from **47.40 to 50.84 tokens/s** with identical output tokens on all 32 tasks. These R2 development runs used up to 2,048 output tokens. MICRO can change answers. [Benchmarks and scores](docs/bench-results/2026-12-30-r21/README.md#micro-and-expert-caching)

**How much does MICRO change accuracy?** With the same IQ2_XXS weights on an RTX PRO 6000, Full scored 66.0% and B40 scored 62.7% on 1,000 direct-choice MMLU-Pro questions. On HumanEval the ranking depended on missing Python imports. [Paired scores, answers and reproduction steps](docs/bench-results/2026-12-31-ds41-micro-quality/README.md)

**32K context with DSpark.** The [r21 Linux test](docs/bench-results/2026-12-30-r21/README.md#long-context) on an H100 NVL recovered the exact phrase hidden near the start of a 32,728-token prompt. Let Auto size the context or request `--auto --max-context 32768`. [Get started on Windows or Linux](docs/models/ds41-r2.md)

### Qwen4 on five NVIDIA systems

**1.45× to 4.53× the generation rate of llama.cpp** on the same Qwen4 AD-IQ2_XS weights. On an RTX 5060 Ti with 16 GB of VRAM, atomic-engine reached **183.22 tokens/s**.

<img src="docs/media/qwen4-linux.svg" width="100%" alt="Qwen4 generation on five Linux systems. atomic-engine generated 40.05 and 78.84 tokens/s on two RTX 3060 Ti systems, 74.43 on RTX 3060, 162.35 on RTX 5070 and 183.22 on RTX 5060 Ti.">

Both engines used MTP on Linux CUDA. Rates cover generation after the first token across three requests per system, excluding model loading and prompt processing. [Systems and settings](docs/bench-results/2026-12-30-r21/README.md#five-linux-systems) · [Per-request CSV](docs/bench-results/2026-12-30-r21/qwen4-linux.csv)

<a id="qwen4-35b-a3b-on-7-nvidia-gpus--atomic-engine-vs-llamacpp-vs-strata"></a>

<a id="qwen4-35b-on-seven-nvidia-gpus"></a>
<details>
<summary>Earlier Qwen4 comparison · AD-IQ3_S on seven NVIDIA GPUs</summary>

On the four 8–12 GB cards, atomic-engine generated **2.37–3.12×** as many tokens per second as llama.cpp. Both engines used the same 31 GB AD-IQ3_S file. For each GPU, the chart takes the faster of two llama.cpp v1.1.1 runs, one with default flags and one with MTP.

<img src="docs/media/qwen4-35b-decode.svg" width="100%" alt="Qwen4 generation speed. On the RTX 4060 Ti 8 GB, atomic-engine generated 74.2 TPS and llama.cpp 31.3 TPS. On the RTX 5090 the rates were 417.2 and 291.6 TPS.">

Each configuration ran one warm request with an 80-token prompt, 512 output tokens, temperature zero and thinking off. [Full report including Strata and commands at `d4e2ec90f`](docs/bench-results/2026-12-05-qwen4-35b-7-nvidia/README.md) · [Raw CSV](docs/bench-results/2026-12-05-qwen4-35b-7-nvidia/results.csv)

</details>

### Muse Glimmer 1.5 on eight devices

On the same 494-token coding prompt, [Muse Glimmer 1.5 30B](docs/MUSE_GLIMMER.md) with `--auto` generated **53.02 tokens/s** on the 8 GB RTX 3070, compared with **36.89 tokens/s** for llama.cpp. On the M4 Max, the rates were **114.70** and **17.85 tokens/s**.

<img src="docs/media/muse-glimmer-15-decode.svg" width="100%" alt="Muse Glimmer 1.5 30B generation speed on eight devices. On code-115, atomic-engine generated 1.18–2.40 times as many tokens per second as llama.cpp on NVIDIA and 6.43 times as many on the M4 Max.">

Each engine generated 500 tokens on a single `code-115` request per device without prompt reuse. Both used GSQ-RCO IQ2 on NVIDIA and IQ4_XS on the Mac. We compared development builds of atomic-engine with llama.cpp b13368 on Linux and b10809 on macOS. Outputs can differ even at temperature zero.

<details>
<summary>Prompt processing and generation on short and long inputs with atomic-engine</summary>

On the 8 GB RTX 3070, atomic-engine starts copying two feed-forward layers from RAM while the GPU computes earlier layers. That cut the time for the longer request from **32.78 to 23.50 seconds**. On the M4 Max, vectorized attention raised generation from **40.80 to 51.93 tokens/s** on the 8,192-token prompt.

Rates show **prompt processing / generation** in tokens per second. Each request produced 500 tokens without prompt reuse. The two prompts are different coding tasks.

| Device | 494 input tokens | Longer input | Longer prompt / generation |
| --- | ---: | ---: | ---: |
| RTX 3060 · 12 GB | 349.64 / 32.34 | 8,192 | 355.09 / 24.25 |
| RTX 3070 · 8 GB | 307.85 / 53.02 | **3,584** | 329.41 / 39.55 |
| RTX 3090 · 24 GB | 1045.72 / 115.46 | 8,192 | 1177.71 / 66.56 |
| RTX 4090 · 24 GB | 2193.61 / 229.36 | 8,192 | 2395.88 / 138.02 |
| RTX 5060 Ti · 16 GB | 797.16 / 62.46 | 8,192 | 843.13 / 51.06 |
| RTX 5090 · 32 GB | 3122.63 / 183.13 | 8,192 | 3600.09 / 148.84 |
| NVIDIA GB10 · 128 GB shared | 724.13 / 57.57 | 8,192 | 796.28 / 41.77 |
| M4 Max · 48 GiB shared | 205.23 / 114.70 | 8,192 | 198.10 / 51.93 |

The RTX 3070 used a 4,096-token context, so its longer prompt contained 3,584 tokens. The GB10 and M4 Max use shared memory.

</details>

[Compare with llama.cpp, Strata, Magnitude and Basalt](docs/bench-results/2026-12-28-muse-glimmer/MATRIX.md) · [Rates and total time (CSV)](docs/bench-results/2026-12-28-muse-glimmer/overview.csv) · [Multi-prompt results and methodology](docs/bench-results/2026-12-28-muse-glimmer/README.md)

<a id="nemochonk-nano-95b-on-816-gb-gpus"></a>

### NemoChonk Nano 95B on seven NVIDIA GPUs

With **MXFP4_MOE**, atomic-engine generated **1.57–2.33×** as many tokens per second as llama.cpp across seven GPUs. On the RTX 4090 with 24 GB, atomic-engine reached **74.19 TPS** versus **31.77 TPS** for llama.cpp.

<img src="docs/media/nano-95b-decode.svg" width="100%" alt="NemoChonk Nano 95B MXFP4_MOE generation speed. On the RTX 5090, atomic-engine reached 135.84 TPS and llama.cpp 77.48 TPS, a 1.75× speedup.">

Each rate is the median across three different 4,096-token prompts after warmup, with 128 output tokens per request. These Vast.ai hosts had more RAM than the 16 GB laptop above.

<details>
<summary>IQ2_M generation speed on the same seven GPUs</summary>

| IQ2_M · GPU | atomic-engine | llama.cpp |
| --- | ---: | ---: |
| RTX 3070 · 8 GB | 30.56 TPS | 29.49 TPS |
| RTX 3060 · 12 GB | 29.40 TPS | 21.92 TPS |
| RTX 4070 Ti SUPER · 16 GB | 67.88 TPS | 49.50 TPS |
| RTX 3090 · 24 GB | 86.97 TPS | 56.68 TPS |
| RTX 4090 · 24 GB | 107.15 TPS | 46.47 TPS |
| RTX 5090 · 32 GB | 148.80 TPS | 132.76 TPS |
| RTX 4090 · 48 GB | 123.09 TPS | 117.64 TPS |

</details>

The [8–16 GB](docs/bench-results/2026-12-28-nemochonk-vast/low-vram/README.md) and [24–48 GB](docs/bench-results/2026-12-28-nemochonk-vast/iteration-2/README.md) reports include both formats, Strata results for MXFP4_MOE and the raw data. They label the [experimental CUDA build](docs/bench-results/2026-12-28-nemochonk-vast/iteration-2/README.md#reproduce) PolyStrata. The worker ran with drafting off. Both engines reported generation rates internally. The llama.cpp build was b13747. CPU thread counts varied across engines on the two 4090 hosts.

<a id="auto-3-results"></a>
<a id="qwen4-35b-a3b-iq2_xs--r7-and-auto-3-on-cuda"></a>

### Qwen4 Auto 3 generation speed

This earlier comparison measured **14.9–52.4%** higher generation speed with Auto 3 and a DFlash2 draft than with r7 and embedded MTP. The RTX 4070 Laptop in this test had **64 GB of RAM**.

| Qwen4 IQ2_XS · GPU | r7 TPS | Auto 3 TPS | Gain |
| --- | ---: | ---: | ---: |
| RTX 4070 Laptop · 8 GB | 59.72 | **91.00** | +52.4% |
| RTX 4070 · 12 GB | 113.23 | **134.60** | +18.9% |
| RTX 4060 Ti · 16 GB | 106.21 | **122.04** | +14.9% |
| RTX 3090 · 24 GB | 137.64 | **190.66** | +38.5% |

Each build ran three 8,192-token prompts three times per GPU with 129 output tokens. Rates combine all nine runs. Auto 3 (`bbb9c2547`) also had a DFlash2 draft and an expert placement profile. Output tokens differed across builds. [All 72 requests](docs/bench-results/2026-12-17-qwen4-auto3/README.md)

### More measurements

- **Qwen4 on Python code.** A separate Auto 3 experiment on a Linux RTX 3090 (24 GB) reached **331.26 TPS** across three runs of the Python prompt and **227.12 TPS** across all nine requests. This used GSQ-RCO IQ3_XXS, DFlash2 and a 32 GiB worker budget on a host with more RAM. [All 54 runs and memory limits](docs/bench-results/2026-12-17-qwen4-auto3-ple/README.md)
- **Qwen4 after 32K input tokens.** With AD-IQ3_S and embedded MTP, the RTX 5090 Laptop (24 GB VRAM, 32 GB RAM) reached a median **204.66 TPS** across three warm 128-token replies on Windows at `96b0aac5b`. A separate M4 Max run (48 GB unified memory) reached **106.27 TPS** on one reply. [CUDA results and range](docs/QWEN4_POLY.md#qwen4-iq3-context-comparison-on-msi) · [Metal results](docs/QWEN4_POLY.md#metal-prompt-and-decode-changes-after-0ff479204)
- **DeepSeek with the separate Maya worker.** The [earlier Maya measurements](tools/maya/README.md#cache-and-drafting) used a warm prose request through Atomic Chat Core. For the shared CUDA worker, see [MICRO and DSpark](#deepseek-v41-flash-1214).

<a id="which-model-should-i-pick"></a>
<a id="model-coverage-by-backend"></a>

## Models

| Model | NVIDIA CUDA | Apple Silicon | Start here |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** | Measured · Windows and Linux | Measured · M4 Max | [HTTP setup](#quick-start) |
| **NemoChonk Nano 95B-A7B Preview** | Experimental · measured | Experimental | [Native worker and CLI](docs/NEMOCHONK.md) |
| **Muse Glimmer 1.5 30B** | Experimental · Linux and Windows | Experimental · M4 Max | [Auto setup and model files](docs/MUSE_GLIMMER.md) |
| **DeepSeek V4.1 Flash 1214** | CUDA 13 · Linux measured · Windows startup and short requests with zero-filled weights | Unsupported | [Setup and local files](docs/models/ds41-r2.md) |
| Qwen3.6-35B-A3B | Measured | Measured · M5 Ultra | [Model guide](docs/models/qwen36.md) |
| LFM2.5-24B-A2B | Measured | [Smoke test](docs/MAC.md#lfm25-real-weight-smoke-test) · M5 Ultra | [Model guide](docs/models/lfm25.md) |
| Inkling 2 Mini | Experimental · measured | Measured · M5 Ultra | [Model guide](docs/models/inkling.md) |

**Choosing a Qwen4 download.** Start with `AD-IQ2_XS` (24.23 GB) on an 8 GB GPU. The RTX 4070 laptop with 16 GB of RAM also ran `AD-IQ3_S` (31.09 GB) at 39.7 TPS and `AD-Q4_K_M-Compact` (36.02 GB) at 31.4 TPS after 2,048 input tokens. Change `--model` in the setup command to try another size. [All Qwen4 files](docs/models/qwen4.md) · [Windows measurements](docs/qwen4-cuda-auto.csv)

<details>
<summary>More models and backend coverage</summary>

The Metal installer lists [GLM 5.3 Flash](docs/models/glm.md), [DeepSeek V4 Flash](docs/models/deepseek.md), [Ornith 1.5](docs/models/ornith.md), [Tiel Coder](docs/models/tiel.md), [Gemma 4](docs/models/gemma4.md) and [MiniCPM-V 4.7](docs/models/minicpmv.md). Full-weight Mac validation is pending for these models.

The native catalog also includes [Flint](docs/models/flint.md), [Clover](docs/models/clover.md), [Groot](docs/models/groot.md), [Kolibri 1](docs/models/kolibri.md) and [Ornith 1.5 122B](docs/ORNITH.md). Separate upstream workers serve [Qwen3.8-Flash-Next](docs/models/qwen38.md) and [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18).

</details>

<a id="what-atomic-engine-focuses-on"></a>
<a id="how-does-it-work"></a>

## How it works

A mixture-of-experts model uses only some of its experts for each token. On a PC with a discrete GPU, atomic-engine can keep frequently used experts in VRAM and run others on the CPU. System RAM caches weights from the SSD. If the cache fills up, the engine may need to read them again.

```mermaid
flowchart LR
    A[App or coding agent] --> B[Local HTTP server]
    B --> C[Native worker]
    C --> D[GPU experts in VRAM]
    C --> E[CPU experts in RAM]
    F[Model weights on SSD] --> E
    F --> D
```

### Automatic memory management

The worker checks RAM and GPU memory after loading and between requests, including for Muse Glimmer and NemoChonk Nano. If another app needs space, it can release temporary buffers, shrink the expert cache or drop cached state for an inactive chat. Active and pinned chats stay intact. The cache can grow again when memory is available. Resuming a chat may take longer if the worker has to read its history again.

In a [Windows CUDA pressure test](docs/bench-results/2026-12-30-cuda-memory-auto/README.md), free VRAM rose from **396 to 668 MiB** on an RTX 4070 Laptop running Qwen4 AD-IQ2_XS with a 4,096-token context. The test simulated a shortfall. The worker released real allocations.

Idle balancing is on by default. Set `STRATA_POLY_MEMORY=auto` for logs or `STRATA_POLY_MEMORY=off` to disable it, then restart the worker. [Backend limits and model-specific behavior](docs/BACKENDS.md#automatic-memory-balancing)

### Prompt and generation memory

On supported CUDA systems, the engine can lend spare VRAM to the expert cache between prompt batches. [BasinKV](docs/BASINKV_QSA.md) stores older context in INT8 and selects relevant history for attention. With embedded MTP, Qwen4 proposes and verifies several tokens at a time using its own weights.

<a id="qwen4-on-cuda-with-mtp"></a>
<a id="qwen4-on-metal-with-mtp"></a>
<a id="build-on-the-mac"></a>
<a id="start-the-engine"></a>
<a id="qwen4-auto-3"></a>
<a id="qwen4-on-cuda-with-auto-3"></a>
<a id="qwen4-dflash2"></a>
<a id="qwen4-with-dflash2"></a>

## Native worker

The [native Qwen4 guide](docs/QWEN4_NATIVE.md) covers [CUDA](docs/QWEN4_NATIVE.md#cuda) and [Metal](docs/QWEN4_NATIVE.md#metal) builds. The `strata-poly --serve` worker exchanges token IDs over stdin and stdout. Use the [quick start](#quick-start) for HTTP.

- [Auto 3](docs/QWEN4_NATIVE.md#auto-3) lets a single CUDA worker choose between ordinary decoding, embedded MTP and an optional DFlash2 draft.
- [Manual DFlash2](docs/QWEN4_NATIVE.md#dflash2) lets you compare a separate draft with MTP on one greedy text request.

<a id="something-went-wrong"></a>

## Documentation

- [Troubleshooting](docs/TROUBLESHOOTING.md) · [Client settings](docs/DETAILS.md#using-it) · [Integration guide](docs/DEVELOPER_INTEGRATION_HANDOFF.md)
- [Qwen4 settings](docs/QWEN4_POLY.md) · [Quantization](docs/QUANTS.md) · [Engine internals](docs/BACKENDS.md)
- [AMD HIP](docs/AMD_HIP.md) · [Intel Arc](docs/INTEL_ARC.md) · [Older GPUs](docs/OLDER_GPUS.md) · [Multi-GPU](docs/MULTI_GPU.md)

Some guides and translations use upstream names and releases. For atomic-engine, use this checkout or the [atomic-engine releases](https://github.com/AtomicBot-ai/atomic-engine/releases/latest). The Qwen4 quick start covers single-device CUDA and Metal only.

## Contributing

[Report an engine issue in Atomic Chat](https://github.com/AtomicBot-ai/Atomic-Chat/issues) with your revision, OS, GPU, VRAM, RAM, exact model file and command. For performance reports, include input and output lengths, draft settings and generation speed in TPS. Remove credentials and private prompts from logs. [Contribution guidelines](.github/CONTRIBUTING.md) · [Benchmark protocol](docs/BENCHMARK_PROTOCOL.md)

## Acknowledgments

### Special thanks to PolyStrata

atomic-engine is a fork of [PolyStrata](https://github.com/simplexai-labs/PolyStrata). Thank you to [VecSzn](https://github.com/VecSzn) and the PolyStrata contributors for building and sharing the multi-model runtime that powers atomic-engine.

### Special thanks to Strata

Thank you to [Niko1221](https://github.com/Niko1221) and the [Strata](https://github.com/Niko1221/Strata) contributors for the original Qwen engine, GPU and CPU inference work, installer, server and web interface that we inherited through PolyStrata.

## Credits and license

[AtomicBot](https://github.com/AtomicBot-ai) develops atomic-engine. The runtime uses parts of [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). We thank its maintainers and contributors for their foundational work on local model inference and quantization.

Thanks to the [Extensa contributors](https://github.com/dialectmaterial/extensa/tree/fd80c0393bd8c1a0768f5ecacaa1e640eb483474). We studied their Qwen4 implementation when designing our experiments on expert cache warm-up, swap budgets and separate DFlash2 proposal and verification windows.

The Qwen4 model is by the Qwen team. The GGUFs used in the Qwen4 benchmarks are distributed by [AtomicChat](https://huggingface.co/collections/AtomicChat/qwen-4-35b-a3b). The inherited model integrations also build on the work of the Qwen team, Liquid AI, Google, DeepSeek, Recursive, Thinking Machines, GrootTeam, Aleph Alpha, DiffuSpace, ornith-ai, OpenBMB, Tencent, and model quantizers and contributors including ISTA-DASLab, UkisAI, neuralll, Unsloth, patrickbdevaney, bartowski, Hob-forge, maternion, IsValorum, mudler, peculiar-ragdoll and iMilnb.

See [upstream engine credits](docs/HOW_IT_WORKS.md#credits), [detailed credits and licenses](docs/DETAILS.md#credits-and-licenses), the linked model guides and the [previous README's full model credits](https://github.com/AtomicBot-ai/atomic-engine/blob/d4e2ec90f87d777a64dcc22fd2f2c6f2330edfb8/README.md#credits-and-license) for attribution and original measurements.

The repository is distributed under the [MIT License](LICENSE), with existing upstream copyright notices preserved. Some third-party components have their own licenses. Model weights are distributed separately and are subject to their respective licenses. See [license details](docs/HOW_IT_WORKS.md#license).
