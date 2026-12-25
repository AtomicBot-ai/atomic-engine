# Qwen4-35B-A3B

For Windows with 8 GB VRAM and 16 GB RAM, follow the
[Qwen4 Poly setup](../../README.md#qwen4-on-windows-with-8-gb-vram-and-16-gb-ram).
The `qwen4-poly` family supports automatic MTP on single-GPU CUDA with an embedded draft block.
See [Poly engine settings](../QWEN4_POLY.md) for CUDA and Metal.

## Windows RX 6700 XT

The experimental HIP path runs `strata-poly` directly on one gfx1031 card.
The [hardware report](../bench-results/2026-12-20-rx6700xt-qwen4/README.md) covers one
Swift Qwen4 35B A3B IQ4_XS GGUF. The packaged setup and other cards remain unverified here.

In an x64 Developer PowerShell with Python, CMake and Ninja on PATH, set `ROCM_PATH` to
the Windows ROCm SDK root. The tested ROCm 10.2.0 install includes Clang, the libraries
and the gfx1031 device package with `.kpack/blas_lib_gfx1031.kpack`. From the repo root run

```powershell
python -B terminal/tools/hip/gfx1031.py --jobs 4
python -B terminal/tools/hip/gfx1031.py --check
```

The first command builds, stages the runtime and checks the GPU without a model.
The second repeats the checks. Keep `bin/rocblas` and the sibling `.kpack` directory
when moving the build. With `$env:GGUF` set to your model file, start the stdio worker with

```powershell
$env:HIP_VISIBLE_DEVICES = "0"
& .\build\hip-gfx1031\bin\strata-poly.exe --serve --model $env:GGUF --max-context 16384 --threads 8 --no-draft --kv iq4_nl
```

Wait for `READY` and send `QUIT` on its own line to exit. The optional `--kv iq4_nl`
quantizes both keys and values. It requires resident KV, a single sequence and no drafting.
Attention also keeps expanded signed codes and scales in VRAM. Omit the flag for the usual FP16 cache.

## Additional strata-poly downloads

The AtomicChat catalog keeps its existing names. For the other Qwen4 files use the matching family.
All three use the same `strata-poly` executable as `qwen4-poly`. Setup pins the file sizes and SHA-256 digests.

| Setup family | Repository | Revision |
| --- | --- | --- |
| `qwen4-unsloth` | Unsloth | `3260a77d6f04ad2a5b227b1915b6a1d148140fad` |
| `qwen4-gsq` | ISTA-DASLab GSQ-RCO | `5ad37d0645bfce69cab202c1077fad1243e25bed` |
| `qwen4-gsq-swift` | UkisAI Swift GSQ-RCO | `e7d39139c8de44ba535ae9b10c56bfa34870f160` |

## Strata engine (family qwen4)

Experimental text generation with the [AtomicChat GGUF files](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/tree/68efc5e44f4c93ea83c72e6716c3e5d6d097511d).
Run setup from this checkout. It builds a separate `strata` engine for this model.

```sh
./setup.sh --setup --family qwen4 --model AD-Q4_K_M-Compact --yes
```

If you already have the files, add `--gguf-dir /absolute/path/to/files --no-download-models`.
Keep the original filenames. Setup checks the file sizes and SHA-256 hashes.

Choose a download with `--model`. These are decimal GB on disk. Memory use also depends on the context and the expert cache.

- `AD-IQ2_XS` (24.23 GB)
- `AD-IQ3_S` (31.09 GB)
- `AD-IQ4_XS` (35.43 GB)
- `AD-Q4_K_M-Compact` (36.02 GB)
- `AD-Q4_K_M` (38.58 GB)
- `AD-Q5_K_M` (43.65 GB)
- `AD-Q6_K` (54.14 GB)
- `Q8_0` (59.99 GB across two files, both required)

Compact saves space in the token lookup table. All eight filesets have 40 main layers
and one extra layer for predicting draft tokens. Setup skips that layer and disables
drafting. Use one GPU. Images, MLX weights and the BF16 reference are outside this setup.

The C++ loader checked the tensor directories of all eight sizes. This checks shapes
and byte ranges only. CUDA and HIP builds are untested. There is no prebuilt package,
Control or SYCL support for this setup.

On an Apple M4 Max with 48 GB of unified memory, the Metal engine loaded
`AD-Q4_K_M-Compact` and answered a short arithmetic prompt with `4` followed
by the end-of-message token. This used a 2,048-token context and greedy decoding.
Generation with the other seven sizes and long contexts remains untested.
