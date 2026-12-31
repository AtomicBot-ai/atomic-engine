# DeepSeek V4.1 Flash 1214 with reasoning on 100 paired questions

**Full scored 81/100 with reasoning, MICRO B40 scored 66/100.** In 14 of the 15 losses B40 reached the output limit before it could give a final answer. Without reasoning the difference was one answer.

We took the first 100 questions from the [1,000-question MMLU-Pro comparison](../README.md) in the original sampling order, covering all 14 subjects. We reran both settings on the same machine with the same 2,048-token output limit, including reasoning. These 400 generations form a separate experiment. The original direct-choice benchmark used eight tokens.

| Setting | Full | B40 | B40 − Full | 95% paired interval | B40 losses / gains |
|---|---:|---:|---:|---:|---:|
| Reasoning off | 62/100 | 61/100 | −1 pp | −8 to +6 pp | 7 / 6 |
| Reasoning on | 81/100 | 66/100 | −15 pp | −22 to −9 pp | 15 / 0 |

Reasoning added 19 correct answers for Full and 5 for B40 on balance. The gap widened by 14 percentage points (paired 95% interval for the change in B40 minus Full, −23 to −5 pp). This is an exploratory subset from a known benchmark. It does not establish how the gap changes at other budgets.

## Where the 15 answers went

| With reasoning | Questions | Full correct | B40 correct |
|---|---:|---:|---:|
| Both gave a final letter | 76 | 67 | 66 |
| Only Full gave a final letter | 14 | 14 | 0 |
| Neither gave a final letter | 10 | 0 | 0 |

Every cutoff with reasoning occurred before the closing token. Restricting the comparison to completed pairs selects a different subset. It cannot tell us how many questions B40 would solve with more tokens.

| Setting | Router | Cutoffs | Finished outside the requested format | Mean generated tokens | Mean seconds per request |
|---|---|---:|---:|---:|---:|
| Off | Full | 0 | 3 | 27 | 2.64 |
| Off | B40 | 1 | 4 | 39 | 1.88 |
| On | Full | 10 | 0 | 474 | 11.96 |
| On | B40 | 24 | 0 | 693 | 12.87 |

Times cover prompt processing and generation up to the worker's DONE message, excluding startup. With reasoning, B40 generated about 46% more tokens on average. These are single runs in fixed router order, so timings are descriptive.

[Per-question CSV](thinking.csv) · [Statistics](thinking.json) · [Full responses](full-reason.jsonl) · [B40 responses](b40-reason.jsonl) · [Full settings](full-reason.json) · [B40 settings](b40-reason.json)

## Protocol

- Same [atomic-engine build](https://github.com/AtomicBot-ai/atomic-engine/commit/1e14e329f80d26abd27d14e924448c2380fd9716), [GSQ-RCO IQ2_XXS weights and DSpark](../model.json) as the parent report. This host used one RTX PRO 6000 Blackwell Workstation Edition (97,887 MiB), Ryzen 9 9950X3D, 256,994,443,264 bytes of container RAM, swap disabled, Ubuntu 24.04, Linux 6.8, CUDA 13 and driver 595.112.07.
- Greedy decoding, seed 1, context 8,192, 16 expert threads, no prompt reuse, dynamic expert replacement off. B40 ran first, then Full. Each router saw both settings for each item, alternating which setting went first.
- The pinned 1214 chat template sets reasoning effort to 75/100 for thinking. User tokens and choices are identical in all four conditions. Score only the text after the real closing token (128822) with thinking on. With thinking off score the entire answer. Accept exactly one valid uppercase option letter with optional surrounding whitespace. Cutoffs and format errors receive zero credit.
- The logs retain final token IDs, reasoning lengths, closing-token status, output hashes, timings and worker counters. Reasoning text is omitted. The [scorer](thinking_score.py) resamples the same questions across all four conditions within subjects, 20,000 draws at seed 1214. It reports percentile intervals and exact two-sided McNemar tests.

## Reproduce

Follow the parent [input preparation steps](../reproduce/README.md#rebuild-the-inputs) and install Jinja2. In the same shell use the temporary directory with the regenerated tasks, tokenizer and pilot inputs. The following commands use saved results and require no GPU.

```sh
cd "$work"
scripts="$report/reasoning"
python3 "$scripts/thinking_inputs.py"
cp "$scripts"/{full,b40}-reason.{json,jsonl} .
python3 "$scripts/thinking_score.py"
diff -u "$scripts/thinking.csv" thinking.csv
diff -u "$scripts/thinking.json" thinking.json
```

For new inference use a fresh directory with the same prepared files and the [parent build layout](../reproduce/README.md#optional-fresh-inference). Run `python3 "$scripts/thinking_inputs.py"` then `python3 "$scripts/thinking_run.py"` instead of copying archived runs. Score with the command above. The scorer pins the measured executable's digest. If rebuilding, record the new digest and change that one check for both modes. Expect timings and possibly answers to differ.
