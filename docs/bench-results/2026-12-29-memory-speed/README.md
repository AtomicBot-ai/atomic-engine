# Automatic memory balancing and inference speed on RTX 4070 Laptop

These are native worker timings for atomic-engine on one Windows laptop. Each cell
shows the median with the memory controller off → auto, over six prompts per mode
after warmup. Changes in parentheses compare the two medians. Higher rates and
lower times are better. The last column counts identical 64-token replies out of
six matched pairs.

| Model and condition | Prefill, tok/s | Decode, tok/s | TTFT, ms | Through DONE, ms | Matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Muse | 394.0 → 399.25 (+1.3%) | 10.90 → 10.88 (−0.2%) | 2603 → 2569 | 8479 → 8479 | 6 |
| Muse, high RAM reserve | 400.1 → 399.25 (−0.2%) | 10.65 → 10.67 (+0.2%) | 2567 → 2572 | 8569 → 8570 | 6 |
| Qwen4, MTP | 1400 → 1389 (−0.8%) | 112.3 → 99.3 (−11.6%) | 735 → 745 | 1315 → 1416 | 2 |
| Qwen4, MTP, competing GPU allocation | 1351 → 1375 (+1.8%) | 80.0 → 85.2 (+6.5%) | 761 → 749 | 1572 → 1501 | 0 |
| Qwen4, no drafts | 1393 → 1386 (−0.5%) | 68.60 → 68.80 (+0.3%) | 740 → 743 | 1672 → 1671 | 4 |
| Qwen4, no drafts, competing GPU allocation | 1370 → 1381 (+0.8%) | 70.33 → 70.37 (+0.05%) | 751 → 747 | 1661 → 1656 | 0 |

**Muse.** In both high-reserve launches auto reduced the process working set
by 2142 MiB before `READY`. Windows dropped resident pages of the model file after the worker
had copied the weights it needed. Mean launch time to `READY` was 3.64 s off
and 3.79 s auto. The median full request took about 1 ms longer with auto.
With the regular reserve there was no idle cache operation. All eight launches
placed 31 of 52 FFN layers on the GPU.

**Qwen4 with MTP.** Treat the decode differences as inconclusive. The two off
runs differed in output on all six inputs even at temperature zero. The number
of accepted guesses varied, and individual paired decode changes ranged from
−52% to +47%. In the ordinary series one auto run released 74 MiB of expert
memory and the other did not shrink. With the competing process, auto released
another 198 and 234 MiB respectively. Whole-card free memory just before the
next prompt was 722 MiB in both auto runs and 498 MiB in both off runs.

**Qwen4 without drafts.** With the competing process, auto shrank the expert
allocation from 4410 to 4160 MiB in both launches. The card had 728 MiB free
with auto and 478 MiB with the controller off. Median decode speed changed by
less than 0.1% in that condition. Removing drafts reduced the timing spread,
but reply hashes still differed. Under GPU pressure even two repeats in the
same mode differed on all three inputs. These timings do not establish output
parity or the cause of the differences.

## Workload

Windows 11 Pro, Intel Core i7-14700HX, 64 GB RAM, NVIDIA GeForce RTX 4070 Laptop
8 GiB, driver 621.47. One Release build of `strata-poly` from b563bd21f with the
working tree memory changes, CUDA 13.1.80, SM89, MSVC 19.44. The executable SHA-256 was
`1b6b5e27e229f288b1ffcf63282bc960ac7f57ff8e15da54c6f1e06a25691a38`.
The original Off run left the variable unset. The script now passes
`STRATA_POLY_MEMORY=off` explicitly to reproduce that setting on newer builds.
Auto uses `STRATA_POLY_MEMORY=auto` for balancing and reporting. Off retains the
existing in-request memory checks. This comparison includes the new logging
overhead and excludes any cost common to both modes.

* Each series starts four fresh workers in order off, auto, auto, off. Each worker
  runs one warmup, then three distinct synthetic Python audit prompts without a
  gap. Each prompt contains 1024 token IDs. Each reply has 64 greedy tokens,
  a 4096-token context limit and a stop ID outside the vocabulary. The inputs use
  longest matching GGUF pieces without a chat template. This measures inference
  speed. It does not evaluate answer quality.
* Qwen4 35B AD-IQ2_XS uses `--ple-io mmap` and the bundled expert profile.
  After the ordinary series, a separate CUDA process allocates and touches
  320 MiB, then holds it without issuing more GPU work. After 2.2 seconds,
  the same worker runs three new prompts with that process still present.
  CUDA context overhead is additional. Compare modes **within** each condition.
  The first series uses the default MTP draft window of eight. After observing
  divergent outputs, a second series uses `--no-draft --window 1 --lookup 0` to
  remove the effect of different numbers of accepted guesses.
* Muse Glimmer 1.5 30B IQ2_XXS_XS uses `--auto` for model placement in both modes.
  For the RAM experiment both modes get `--conversation-cache-min-free-mib 65536`.
  This simulates a shortfall without filling system RAM. It can affect other
  host policies too. Performance during active swapping remains untested.

## Reading the numbers

An initial Qwen4 warmup stopped because the GPU temperature parser expected
an integer. The script now accepts fractional readings. The recorded series
started with fresh workers after that fix.

The worker reports prompt and decode times in `DONE`. Rates are tokens read
divided by prompt time and tokens produced divided by decode time. A separate
monotonic timer measures from writing `GEN` until the first token (TTFT) and
until `DONE`. The latter includes pipe overhead. The stream rate uses the 63
intervals between the first and last token. Launch through `READY` is separate.
The controller can act before `READY` or between requests, outside the two
worker timers. The pause for allocating competing VRAM is outside the timings.

[Raw runs](runs.jsonl) include warmups, output hashes, draft acceptance, expert
lookups and selected memory readings in bytes. Run [summarize.py](summarize.py)
to print medians and the range of paired changes. The requests within a process
share cache history. There are only two process pairs per condition.

## Reproduce

Use a fresh benchmark directory with `build/strata-poly.exe` and
`build/qwen4exp-40x256.prof`. Set `QWEN_GGUF` and `MUSE_GGUF` to the respective
model paths. Put the CUDA 13 runtime and `nvidia-smi` on PATH. Use a single idle
GPU with enough memory for the competing process. Copy [measure.py](measure.py)
and [summarize.py](summarize.py) here and run with Python 3.12 in PowerShell.

```powershell
python measure.py qwen normal
python measure.py muse normal
python measure.py muse ram
python measure.py qwen plain
python summarize.py (Get-ChildItem -Name *.json)
```
