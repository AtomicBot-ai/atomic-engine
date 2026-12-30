# atomic-engine R2 · DeepSeek V4.1 Flash 1214 on Windows

Experimental local build for Windows x64, one NVIDIA GPU and CUDA 13.
The Linux release and its speed measurements are separate. Windows throughput
and full-model generation still need testing.

## Run the private HTTP kit

Unpack the zip. Check the archive SHA-256 against the value from the builder.
Use a trusted EXE only. Setup runs the file to identify the build.
Keep the EXE and the adjacent `prior-all.bin` together in a local folder.
Install the NVIDIA driver (580+) and CUDA 13 runtime with cuBLAS.
Set `CUDA_PATH` to the toolkit directory if needed.

In Command Prompt, from the unpacked directory, run

```bat
START-HERE.bat --family ds41-r2 --ds41-package "%CD%\runtime\atomic-engine-r2.exe" --yes
```

A fresh install downloads **257.5 GB** of GGUF weights. You can supply
`--ds41-model` and `--ds41-draft` with absolute paths to the first IQ2_XXS
shard and DSpark instead. Add `--no-start --json` to install without starting.
Use `terminal\run-ds41-r2.bat` to restart. Setup pins the EXE digest and
library paths locally. Rerun explicit setup after moving or rebuilding the EXE.

Auto uses the original MICRO B40 head during prompt processing and verification.
After each 32 verification windows, up to 16 complete expert triples can move
from RAM to VRAM. The limit is 256 per answer. The scheduler keeps a VRAM
reserve and skips moves if it cannot verify resident pages or available memory.
Actual moves appear as `copied` in `DS41_VERIFY_SWAP`. Small cards may use
only the fallback cache. Use `--ds41-no-dynamic-cache` to disable these moves
or `--ds41-mode full` for all six experts. See [the HTTP guide](../../../../docs/models/ds41-r2.md).

## Reproduce the native build from the research checkout

The build uses a pinned ancestor of main plus the R2 source changes.
It leaves the default engine tree untouched. From a full Git checkout
on a POSIX host with tar, patch, curl and Python 3, run

```sh
curl -fL -o prior-all.bin https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/resolve/931c0558b3d0e441276e4f3b8ae09a1ed9370cf8/MICRO/prior-all.bin
bash tools/research/ds41-r2/windows/prepare.sh prior-all.bin r2-win
```

Copy the prepared directory to Windows. Use the VS 2022 x64 Native Tools
Command Prompt with CMake, Ninja and CUDA Toolkit 13. From that directory run

```bat
build.cmd out
```

The default targets are compute_75 PTX, sm_89 and sm_120. Custom targets
set with `DS1214_ARCH` must cover the intended GPU. The setup check assumes
the default PTX baseline. From the checkout you can pass an absolute path to
`out\atomic-engine-r2.exe` instead of the kit EXE.

For a local bundle, run the adjacent `package.py` with the Linux HTTP kit
from ds41-r2-v1, the Windows build output directory and a new zip filename.
The script reuses the pinned tokenizer, template, MICRO, and server resources
and includes the native executable, profile and Windows launcher.
`python launch_probe.py` in a staged kit checks the launch contract against
an intentionally empty GGUF. It does not evaluate any responses.

## Native probes without full weights

Run the compiler commands in `cache_probe.cpp` from the prepared directory.
For the head and optional device activation use these commands with the
original MICRO file in that directory. Choose a supported local target for nvcc.

```bat
set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
nvcc --use-local-env -std=c++20 -arch=native -DSTRATA_DS41_IMPACT_PROBE=1 -Iengine\src\poly micro_probe.cpp engine\src\poly\dsv41_r2_swiglu.cu -o micro_probe.exe
micro_probe.exe micro1214-59d18299467d.bin
```

Windows 11, RTX 4070 Laptop, CUDA 13.1 and MSVC 19.44 exercised the head on
40 synthetic rows and the real GPU cache on 40 synthetic triples. The cache
probe compared 983040 bytes at each of six stages. It checked prompt updates,
the join barrier, a cold page, low memory and a confirmed-window replacement.
The activation probe matched the wide host calculation on 73728 values.
Three values differed from the default host expf path. The Windows launcher
therefore keeps the host activation. Neither probe measures model quality or TPS.
