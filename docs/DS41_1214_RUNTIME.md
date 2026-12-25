# 1214 R2 for Windows CUDA

This opt-in build runs the seven-file 1214 GSQ-RCO IQ2_XXS pack with its matching DSpark draft, MICRO B35 and an 8192-token context. It uses the PolyStrata engine and the Strata token protocol. The ordinary build keeps its existing entry point. The 1214 target excludes the layer study, activation collector and affine probe.

## Get the three runtime files

The [R2 assets on Hugging Face](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-R2-Auto) are stored separately from the source. Access to that repository is required for the initial download. Use an account with read access and the Hugging Face `hf` client. Run from the repository root.

```bat
hf auth login
python terminal\tools\ds41_r2_speed.py --fetch
python terminal\tools\ds41_r2_speed.py
```

The first Python command asks the HF client for the exact revision in the script. It verifies lengths and SHA-256 digests for the three runtime files and the accompanying notice in a temporary directory before installation. The second command checks the local copy offline. The default destination is `.local/ds1214/weights`. Use `--dir PATH` for another location. Keep training data and checkpoints in a separate research workspace. The engine needs only the runtime files.

The download contains the MICRO head, the initial expert frequencies and the optional TurnNet pilot, totaling 768,384 bytes. Obtain the seven matching 1214 GSQ-RCO IQ2_XXS GGUF shards and the 1214 DSpark GGUF separately. The worker does not download any files.

### Source of the startup counts

The table is an unchanged copy of [Project Maya’s 60 KiB expert profile](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/data/expert-profile-ds4.bin). Maya [shipped it in a 1017 update](https://github.com/mw00/project-maya/commit/7a15afc8bd3dba54cd7f39af9961179f6585b33d). It contains a little-endian uint32 counter for each of the 384 experts in each of 40 layers. The exact calibration inputs are unknown. R2 uses the counts for cache placement on 1214. The table contains no model weights.

Keep `EXPERT-PROFILE-NOTICE.md` alongside `expert-profile-ds4.bin` when copying or distributing it. The notice includes the original MIT notices for Project Maya, Strata and DeepSeek. The separate networks and GGUF files have their own terms.

## Build and start

Use an x64 Visual Studio developer shell with Ninja, CMake and CUDA 13 on PATH. Set CUDA_PATH to the toolkit. Use a separate output directory.

```bat
engine\build-1214.cmd build-1214
build-1214\atomic-1214.exe --ds1214-info
set "ASSETS=.local\ds1214\weights"
build-1214\atomic-1214.exe --ds1214-auto "%MODEL%" "%DSPARK%" "%ASSETS%\micro1214-59d18299467d.bin" "%ASSETS%\expert-profile-ds4.bin"
```

Before starting the worker, set MODEL to the first shard and DSPARK to the 1214 draft GGUF. The command above passes the table as the fourth path. The worker looks for turnnet.bin beside the table. If you omit the fourth path, the worker looks for both optional assets beside the EXE. Use a clean environment without STRATA_* settings. The parent must expose one CUDA device. CUDA runtime and cuBLAS libraries must be discoverable by the worker.

The script emits native code for SM 89 and 120 and PTX for compute 75. Other compatible devices may need driver JIT. Set DS1214_ARCH to choose a different CMake architecture list at build time. The executable never selects a cache policy by GPU name. A build target alone does not establish performance or compatibility on untested GPUs.

## What Auto controls

Auto requests a RAM reserve of about five sixteenths of installed RAM, rounded to GiB and clamped to 9–20 GiB. Free RAM caps the request. The existing native allocator accounts for available host memory and refuses to start below its safety floor. The worker requests a reserve of at least 1 GiB of VRAM. After model, prompt and KV allocations, free GPU memory determines whether the optional seed can run. The allocator rechecks capacity after placing the draft. It keeps whole experts only when space permits. With no usable seed the worker can still use the ordinary dynamic cache.

The worker updates host retention at response boundaries using observed residency and the direct GPU path. It never changes MICRO or quantization to make a smaller card fit. Check the DS41_AUTO_RAM, DS41_SCHED_PLAN, DS41_PRELOAD and DS41_IO_POLICY records on stderr. Drain stderr continuously.

## Integration limits

The model manager owns GGUF integrity checks at installation. The EXE checks the pack layout and lengths, then the SHA-256 digests of MICRO, the frequency table and TurnNet before use. A caller must use the matching tokenizer and template. Use one greedy text stream and wait for READY 8192. Send GEN followed by the number of new tokens, temperature=0 and comma-separated token IDs on one line. The first ID is 0. Keep input plus output at most 8184 tokens to allow for verification. Read T records and end the response at DONE. Only send GEN keep=1 for the same conversation with its complete updated prefix. RD12 reports the actual reused and computed counts. Close the worker with QUIT.

This worker provides token I/O on standard streams. An application or gateway supplies HTTP, text formatting and admission control. Long sessions, concurrent clients, other packs and other platforms require separate validation. MICRO is approximate. Token equality against an existing B35 worker only verifies that configuration.

## Turn handling in Auto

The dedicated 1214 worker selects these features when called with paths alone. It never uses the GPU name. The expert pool leaves one physical core for the host where possible, with at least one worker and at most 20. The logical CPU count bounds the pool when Windows cannot report physical cores. The worker does not change affinity.

For an exact repeat with `GEN keep=1`, the worker can restore the state before the last prompt token. For edits or extensions it retains the aligned 64-token boundary. The two snapshots share the 128 MiB checkpoint limit. RAM pressure, cancellation, a changed prefix or invalid state can force recomputation. Use `keep=1` only within one conversation.

The frequency table seeds complete experts when the memory plan permits. On the down-only path or with no loaded triples, the worker skips both rankers. An absent or invalid automatically discovered table leaves the dynamic cache in place. If only TurnNet is unavailable, the frequency rule still works. Explicitly provided files must pass validation. The optional pilot is D41TN001, 123,588 bytes, SHA-256 `d89379e854f4bea2820d60803880d696baebc1c786420afdf1cfe55b1d280ebc`.

At idle after a completed reply, the frequency rule and TurnNet propose swaps against the same resident slots. The worker uses frequency first. On the next completed turn it counts verification groups that needed proposed experts and subtracts groups that needed their victims. TurnNet wins only with a positive gain strictly above frequency. A tie favors frequency. If frequency loses hits and TurnNet fails that test, the worker holds its cache. A skipped turn invalidates the comparison. These estimates describe demand for the proposed swaps. Actual swaps depend on memory and time. The comparison cannot predict wall time. Neither rule changes routing or MICRO.

Only populated slots with matching keys qualify. The worker checks all pages of gate, up and down with QueryWorkingSetEx. It skips nonresident candidates, checks RAM and VRAM reserves and attempts at most 128 replacements per reply. It polls for the next command between experts. The 250 ms budget cannot interrupt an in-flight copy.

On stderr, `DS41_TURN` reports available assets, checkpoint mode and worker count. `DS41_TURN_NET` confirms the ranker was loaded. `DS41_ADAPT` reports the chosen policy, the two estimated gains for the previous plan and the current number of copies. A down-only session has no adaptation records.

## Diagnostics

Add `--baseline` after the paths to replay the original R2 policy. Include the frequency table path to retain the original seed. Alternatively, the individual overrides below reproduce isolated experiments. Any diagnostic flag disables automatic turn selection. The underlying R2 memory planner remains active.

| Flag | Behavior |
|---|---|
| `--snapshot-last` | Enable the second checkpoint. |
| `--turn-profile` | Use only frequency ranking with the explicitly supplied table. |
| `--turn-net FILE` | Use only the pinned network with the explicitly supplied table. |
| `--physical-workers` | Use the physical core allowance without the 20-worker cap, up to 64 workers. |

Choose at most one ranking override. The baseline excludes all other flags.
