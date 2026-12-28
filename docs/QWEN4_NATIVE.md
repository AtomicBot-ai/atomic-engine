# Qwen4 native worker

Use `strata-poly` if your application already handles tokenization and chat templates. In `--serve` mode it exchanges token IDs over standard input and output. For a local HTTP server, follow the [API quick start](../README.md#quick-start).

[Weights](#choose-the-weights) · [CUDA](#cuda) · [Metal](#metal) · [Auto 3](#auto-3) · [DFlash2](#dflash2)

Clone the repository and run the build commands from its root.

```sh
git clone https://github.com/AtomicBot-ai/atomic-engine.git
cd atomic-engine
```

## Choose the weights

For an 8 GB GPU with 16 GB of RAM, start with AtomicChat `AD-IQ2_XS`. Use a fast SSD and put the weights in `Models` under your home folder.

- **Split MTP-v2 files.** Download both shards of one quantization from [AtomicChat](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF#mtp-v2-ggufs). Keep them together and pass the `-00001-of-00002.gguf` file to `--model`.
- **Original single file.** Pass the [original GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/tree/68efc5e44f4c93ea83c72e6716c3e5d6d097511d) directly. The [Windows laptop measurements](QWEN4_POLY.md#cuda-auto-measurements) used these files.

The CUDA and Metal examples use multi-token prediction (MTP) with weights embedded in the model. Adjust the filename to match your download. The worker's `--max-context 33792` leaves room for 1,024 output tokens after a 32,768-token prompt. Reduce it if memory is tight. The HTTP setup calls this limit `--context`.

**Check the worker.** After either `--serve` command below, wait for `READY`. Enter `GEN 8 temperature=0 42,43` and look for `DONE`. Enter `QUIT` to exit.

## CUDA

**Windows / Linux.** Install CMake 3.24 or newer, Ninja, an NVIDIA driver and a compatible CUDA Toolkit. On Windows, install Visual Studio 2022 Build Tools with Desktop development with C++ and use an x64 Developer PowerShell. On Linux, use a CUDA-compatible C++ compiler.

The default CUDA build includes the Qwen4 35B kernels alongside the other models. Build it from the repository root.

```sh
cmake -S engine -B build/qwen4-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON
cmake --build build/qwen4-cuda --target strata-poly -j 4
```

These commands use the first shard of the split IQ2_XS download.

**Windows (PowerShell)**

```powershell
.\build\qwen4-cuda\strata-poly.exe --serve --model "$HOME\Models\Qwen4-35B-A3B-AD-IQ2_XS-PLE-00001-of-00002.gguf" --max-context 33792
```

**Linux**

```sh
./build/qwen4-cuda/strata-poly --serve --model "$HOME/Models/Qwen4-35B-A3B-AD-IQ2_XS-PLE-00001-of-00002.gguf" --max-context 33792
```

The CUDA worker detects the embedded MTP draft when available, chooses prompt batch sizes and adapts expert placement to memory pressure. Leave the expert RAM budget on Auto to start. Add `--no-draft` to disable MTP. See [CUDA settings](QWEN4_POLY.md#automatic-cuda-settings) for manual controls.

**MTP-v2.** Versions r4 and newer of atomic-engine choose the MTP input normalization from the embedded head when MTP is active. The known MTP-v2 head uses `pooled` across four streams. Older or unrecognized heads use `stream`. Check the `Qwen4 MTP hidden-input RMS` startup line. You can override the choice with `--mtp-hnorm stream` or `--mtp-hnorm pooled`.

**Automatic CUDA settings.** On compatible single-GPU Qwen4 text runs, both the native worker and new CUDA setup configurations use [BasinKV](BASINKV_QSA.md). It stores the older context in INT8, uses QSA to select relevant history and uses Horizon for prompt processing. On supported CUDA VMM systems, adaptive VRAM lets experts use spare memory between prompt batches. Keep the memory reserve for other GPU work.

With the embedded MTP weights and device verification available, the worker chooses a window of up to four positions, looks for repeats of at least eight tokens and scores the first 131072 vocabulary entries for proposals. Look for `BasinKV MTP window=auto max=4 lookup=8 draft-vocab=131072` on stderr. The target checks proposals against its full vocabulary. No second download is needed for MTP.

Existing launch scripts keep explicit flags. Remove saved `--kv fp16`, `--window 2` and `--lookup 0` to allow automatic selection. To reproduce the earlier native KV configuration, use `--no-basinkv --kv fp16 --window 2 --lookup 0 --draft-vocab 0`. Use `--no-adaptive-vram` to disable borrowing. Changing attention or verification width can change the generated text.

## Metal

**Apple Silicon, macOS 15 or newer.** Install the Xcode command line tools and CMake 3.24 or later. Extract [Apple's metal-cpp headers](https://developer.apple.com/metal/cpp/) to `~/metal-cpp`, so that `~/metal-cpp/Metal/Metal.hpp` exists.

<a id="build-on-the-mac"></a>

```sh
cmake -S engine/metal -B build/qwen4-metal \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_METAL_POLY=ON \
  -DMETAL_CPP_DIR="$HOME/metal-cpp"
cmake --build build/qwen4-metal --target strata-poly -j 6
```

Keep the checkout in place because the binary reads Metal shader sources at runtime. This command uses the original single-file IQ2_XS download.

<a id="start-the-engine"></a>

```sh
./build/qwen4-metal/strata-poly --serve --model "$HOME/Models/Qwen4-35B-A3B-AD-IQ2_XS.gguf" --max-context 33792 --qwen4-metal-fast --qwen4-mtp --window 2 --lookup 0
```

The fast Metal path uses incremental expert buffers and spin polling, which can increase CPU usage. MTP is explicitly enabled here. Ordinary Metal setup defaults to no MTP. See [Qwen4 engine notes](QWEN4_POLY.md) for memory behavior and options.

## Auto 3

Use `--spec-auto` to let a single Qwen4 worker choose between native decoding, embedded MTP and an optional DFlash2 draft. Build the worker from this checkout using the [CUDA instructions above](#cuda). The r7 release predates this option. Check that `strata-poly --help` lists `--spec-auto`.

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
- Use one device and one sequence. Omit `--dflash2-auto`, `--no-draft` and batch mode. Reused prefixes keep their KV format. See [Auto 3 settings](QWEN4_POLY.md#auto-3-for-single-sequence-qwen4) for calibration, memory limits and diagnostics.

## DFlash2

The following examples select DFlash2 directly for a single greedy text request. For the HTTP server, conversations, images or sampling, leave this manual mode off. MTP is the default CUDA choice when available. Compare both on your own prompts, since a longer draft helps only when enough consecutive tokens match.

1. Use atomic-engine r4 or newer, or build the [CUDA worker above](#cuda). Check that `strata-poly --help` lists `--qwen4-dflash2`.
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
* With native KV or Metal the automatic limit is four. Small prompt batches can lower the limit further. On Apple Silicon use the Metal executable [built above](#metal) and omit CUDA flags. Explicit `auto8` requires CUDA device QSA and room for eight rows.
* Use `--window auto4` for a smaller adaptive window, or `--window 4` for the previous fixed setting. Wider verification needs more memory. Branching stays opt-in.
* Use `--lookup 0` to disable copying repeated passages or `--draft-vocab 0` to score all proposal tokens. The target still verifies copied tokens. See [DFlash2 controls and limitations](QWEN4_DFLASH2_TAPS.md#native-greedy-decoding).
