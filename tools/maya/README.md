# Project Maya for Atomic Engine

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
